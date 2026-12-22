/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include "xenia/kernel/nui/pose_estimator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "xenia/base/cvar.h"
#include "xenia/base/logging.h"
#include "xenia/kernel/nui/onnx_model.h"

DEFINE_bool(kinect_webcam_keep_sides, true,
            "Keep the pose's left and right from turning the other way round "
            "from one webcam picture to the next, as it can when someone "
            "stands sideways to the webcam.",
            "Kernel");

namespace xe {
namespace kernel {
namespace nui {

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr int kDetectorSize = 224;
constexpr int kLandmarkSize = 256;
// The landmark model's 39: the 33 of the pose, then two that frame the next
// frame's square (33, the hip center, and 34), and four more.
constexpr int kModelLandmarks = 39;
constexpr float kMinDetectionScore = 0.5f;
constexpr float kMinPresence = 0.5f;
constexpr float kNmsOverlap = 0.3f;
// Looking for another person is the detector's work again, so it's done every
// so many frames while only one is followed.
constexpr int kSearchEveryFrames = 6;
// A person in a detection is the one followed if their hips are within this
// fraction of the square's size from the followed one's.
constexpr float kTakenRadius = 0.18f;
// Two slots following the same person: their squares' centers this close.
constexpr float kSameBody = 0.15f;
// The sides are turned round when that follows the last frame's pose this
// much better (the distances' ratio), and the pose moved at least this far on
// average (meters) otherwise.
constexpr float kSidesBetter = 0.6f;
constexpr float kSidesMinMove = 0.10f;

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The detector's anchors, its SSD configuration with fixed-size anchors: 2
// per cell of a 28x28 grid (stride 8), a 14x14 (16), and 6 of a 7x7 (the
// three stride-32 layers together).
std::vector<float> SsdAnchors() {
  const int strides[] = {8, 16, 32, 32, 32};
  constexpr int kLayers = 5;
  std::vector<float> anchors;
  for (int layer = 0; layer < kLayers;) {
    int last = layer;
    while (last + 1 < kLayers && strides[last + 1] == strides[layer]) {
      ++last;
    }
    const int per_cell = 2 * (last - layer + 1);
    const int size = (kDetectorSize + strides[layer] - 1) / strides[layer];
    for (int y = 0; y < size; ++y) {
      for (int x = 0; x < size; ++x) {
        for (int i = 0; i < per_cell; ++i) {
          anchors.push_back((x + 0.5f) / size);
          anchors.push_back((y + 0.5f) / size);
        }
      }
    }
    layer = last + 1;
  }
  return anchors;
}

// A frame's RGB at (x, y), pixel centers on whole numbers, black outside.
void SampleBilinear(const uint8_t* rgb, int width, int height, size_t stride,
                    float x, float y, float out[3]) {
  const float fx = std::floor(x);
  const float fy = std::floor(y);
  const int x0 = int(fx);
  const int y0 = int(fy);
  const float wx = x - fx;
  const float wy = y - fy;
  out[0] = out[1] = out[2] = 0.0f;
  for (int dy = 0; dy < 2; ++dy) {
    const int py = y0 + dy;
    if (py < 0 || py >= height) {
      continue;
    }
    const float weight_y = dy ? wy : 1.0f - wy;
    for (int dx = 0; dx < 2; ++dx) {
      const int px = x0 + dx;
      if (px < 0 || px >= width) {
        continue;
      }
      const float weight = weight_y * (dx ? wx : 1.0f - wx);
      const uint8_t* p = rgb + py * stride + px * 3;
      out[0] += p[0] * weight;
      out[1] += p[1] * weight;
      out[2] += p[2] * weight;
    }
  }
}

}  // namespace

PoseEstimator::Roi PoseEstimator::Roi::FromPoints(float x0, float y0, float x1,
                                                  float y1) {
  // MediaPipe's alignment points rect: centered on the first point, twice
  // their distance across, turned so the second is straight up from the
  // first, then enlarged 1.25 times.
  float rotation = kPi * 0.5f - std::atan2(-(y1 - y0), x1 - x0);
  rotation -= 2.0f * kPi * std::floor((rotation + kPi) / (2.0f * kPi));
  return {x0, y0, 2.0f * std::hypot(x1 - x0, y1 - y0) * 1.25f, rotation};
}

void PoseEstimator::Roi::ToImage(float u, float v, int out_size, float& x,
                                 float& y) const {
  const float c = std::cos(rotation);
  const float s = std::sin(rotation);
  const float scale = size / out_size;
  const float du = (u - out_size * 0.5f) * scale;
  const float dv = (v - out_size * 0.5f) * scale;
  x = cx + c * du - s * dv;
  y = cy + s * du + c * dv;
}

float PoseMask::At(float x, float y) const {
  if (!valid_) {
    return 0.0f;
  }
  // Roi::ToImage undone.
  const float dx = x - cx_;
  const float dy = y - cy_;
  const float u = (cos_ * dx + sin_ * dy) / scale_ + kSize * 0.5f;
  const float v = (-sin_ * dx + cos_ * dy) / scale_ + kSize * 0.5f;
  if (!(u >= 0.0f && v >= 0.0f && u < kSize - 1 && v < kSize - 1)) {
    return 0.0f;
  }
  const int u0 = int(u);
  const int v0 = int(v);
  const float wu = u - u0;
  const float wv = v - v0;
  const uint8_t* p = &values_[size_t(v0) * kSize + u0];
  const float top = p[0] + (p[1] - p[0]) * wu;
  const float bottom = p[kSize] + (p[kSize + 1] - p[kSize]) * wu;
  return (top + (bottom - top) * wv) * (1.0f / 255.0f);
}

void PoseMask::Bounds(float& x0, float& y0, float& x1, float& y1) const {
  const float half = kSize * 0.5f * scale_;
  const float extent = half * (std::abs(cos_) + std::abs(sin_));
  x0 = cx_ - extent;
  x1 = cx_ + extent;
  y0 = cy_ - extent;
  y1 = cy_ + extent;
}

PoseEstimator::~PoseEstimator() = default;

std::unique_ptr<PoseEstimator> PoseEstimator::Create(
    const std::filesystem::path& model_dir,
    const std::filesystem::path& onnx_runtime_path, int threads) {
  std::unique_ptr<PoseEstimator> estimator(new PoseEstimator());
  estimator->detector_ = OnnxModel::Load(model_dir / "pose_detector.onnx",
                                         onnx_runtime_path, threads);
  if (!estimator->detector_) {
    return nullptr;
  }
  estimator->landmarker_ = OnnxModel::Load(
      model_dir / "pose_landmarks_detector.onnx", onnx_runtime_path, threads);
  if (!estimator->landmarker_) {
    return nullptr;
  }
  estimator->anchors_ = SsdAnchors();
  return estimator;
}

bool PoseEstimator::Detect(const Frame& frame, Roi& roi, const Taken* taken,
                           int taken_count) {
  // The frame letterboxed into the detector's square, values -1 to 1.
  const float scale =
      float(kDetectorSize) / std::max(frame.width, frame.height);
  const float pad_x = (kDetectorSize - frame.width * scale) * 0.5f;
  const float pad_y = (kDetectorSize - frame.height * scale) * 0.5f;
  input_.resize(kDetectorSize * kDetectorSize * 3);
  float* out = input_.data();
  for (int v = 0; v < kDetectorSize; ++v) {
    for (int u = 0; u < kDetectorSize; ++u, out += 3) {
      SampleBilinear(frame.rgb, frame.width, frame.height, frame.stride,
                     (u - pad_x) / scale, (v - pad_y) / scale, out);
      for (int c = 0; c < 3; ++c) {
        out[c] = out[c] / 127.5f - 1.0f;
      }
    }
  }
  if (!detector_->Run("input_1", input_.data(),
                      {1, kDetectorSize, kDetectorSize, 3},
                      {"Identity", "Identity_1"}, outputs_)) {
    return false;
  }
  const std::vector<float>& boxes = outputs_[0];
  const std::vector<float>& scores = outputs_[1];
  const size_t count = anchors_.size() / 2;
  if (boxes.size() < count * 12 || scores.size() < count) {
    return false;
  }
  // Each candidate's box (center, size) and first two keypoints, in 0 to 1
  // of the letterboxed square.
  struct Candidate {
    float score, x0, y0, x1, y1, kp[4];
  };
  std::vector<Candidate> candidates;
  size_t best = 0;
  for (size_t i = 0; i < count; ++i) {
    const float score = Sigmoid(std::clamp(scores[i], -100.0f, 100.0f));
    if (score < kMinDetectionScore) {
      continue;
    }
    const float* b = &boxes[i * 12];
    const float ax = anchors_[i * 2];
    const float ay = anchors_[i * 2 + 1];
    const float cx = b[0] / kDetectorSize + ax;
    const float cy = b[1] / kDetectorSize + ay;
    const float w = b[2] / kDetectorSize;
    const float h = b[3] / kDetectorSize;
    // Not someone already followed.
    bool is_taken = false;
    if (taken_count) {
      const float hip_x =
          ((b[4] / kDetectorSize + ax) * kDetectorSize - pad_x) / scale;
      const float hip_y =
          ((b[5] / kDetectorSize + ay) * kDetectorSize - pad_y) / scale;
      for (int t = 0; t < taken_count; ++t) {
        if (std::hypot(hip_x - taken[t].x, hip_y - taken[t].y) <
            taken[t].radius) {
          is_taken = true;
        }
      }
    }
    if (is_taken) {
      continue;
    }
    Candidate c = {score,
                   cx - w / 2,
                   cy - h / 2,
                   cx + w / 2,
                   cy + h / 2,
                   {b[4] / kDetectorSize + ax, b[5] / kDetectorSize + ay,
                    b[6] / kDetectorSize + ax, b[7] / kDetectorSize + ay}};
    if (candidates.empty() || score > candidates[best].score) {
      best = candidates.size();
    }
    candidates.push_back(c);
  }
  if (candidates.empty()) {
    return false;
  }
  // Weighted NMS around the best: its keypoints averaged with those of the
  // boxes overlapping it, by score.
  const Candidate& top = candidates[best];
  const float top_area = (top.x1 - top.x0) * (top.y1 - top.y0);
  float kp[4] = {};
  float total = 0.0f;
  for (const Candidate& c : candidates) {
    const float iw = std::min(c.x1, top.x1) - std::max(c.x0, top.x0);
    const float ih = std::min(c.y1, top.y1) - std::max(c.y0, top.y0);
    const float inter = std::max(iw, 0.0f) * std::max(ih, 0.0f);
    const float uni = (c.x1 - c.x0) * (c.y1 - c.y0) + top_area - inter;
    if (uni <= 0.0f || inter / uni <= kNmsOverlap) {
      continue;
    }
    for (int k = 0; k < 4; ++k) {
      kp[k] += c.kp[k] * c.score;
    }
    total += c.score;
  }
  for (int k = 0; k < 4; ++k) {
    kp[k] /= total;
  }
  // Back to frame pixels: the hip center, and a point above it whose
  // distance is the body's size.
  const float x0 = (kp[0] * kDetectorSize - pad_x) / scale;
  const float y0 = (kp[1] * kDetectorSize - pad_y) / scale;
  const float x1 = (kp[2] * kDetectorSize - pad_x) / scale;
  const float y1 = (kp[3] * kDetectorSize - pad_y) / scale;
  roi = Roi::FromPoints(x0, y0, x1, y1);
  return true;
}

bool PoseEstimator::Landmarks(const Frame& frame, const Roi& roi,
                              PoseLandmarks& pose, Roi& next, PoseMask& mask) {
  input_.resize(kLandmarkSize * kLandmarkSize * 3);
  float* out = input_.data();
  for (int v = 0; v < kLandmarkSize; ++v) {
    for (int u = 0; u < kLandmarkSize; ++u, out += 3) {
      float x, y;
      roi.ToImage(float(u), float(v), kLandmarkSize, x, y);
      SampleBilinear(frame.rgb, frame.width, frame.height, frame.stride, x, y,
                     out);
      for (int c = 0; c < 3; ++c) {
        out[c] *= 1.0f / 255.0f;
      }
    }
  }
  if (!landmarker_->Run(
          "input_1", input_.data(), {1, kLandmarkSize, kLandmarkSize, 3},
          {"Identity", "Identity_1", "Identity_4", "Identity_2"}, outputs_)) {
    return false;
  }
  const std::vector<float>& raw = outputs_[0];
  const std::vector<float>& flag = outputs_[1];
  const std::vector<float>& world = outputs_[2];
  const std::vector<float>& segmentation = outputs_[3];
  if (raw.size() < kModelLandmarks * 5 || flag.empty() ||
      world.size() < kModelLandmarks * 3) {
    return false;
  }
  // The model applies its own sigmoid to the presence of a person.
  if (flag[0] < kMinPresence) {
    return false;
  }
  for (int i = 0; i < PoseLandmarks::kCount; ++i) {
    const float* r = &raw[i * 5];
    roi.ToImage(r[0], r[1], kLandmarkSize, pose.image[i][0], pose.image[i][1]);
    pose.presence[i] = Sigmoid(r[4]);
    pose.visibility[i] = std::min(Sigmoid(r[3]), pose.presence[i]);
  }
  // The mask, as logits over the square.
  constexpr size_t kMaskPixels = size_t(PoseMask::kSize) * PoseMask::kSize;
  mask.valid_ = segmentation.size() >= kMaskPixels;
  if (mask.valid_) {
    mask.values_.resize(kMaskPixels);
    for (size_t i = 0; i < kMaskPixels; ++i) {
      mask.values_[i] = uint8_t(
          Sigmoid(std::clamp(segmentation[i], -20.0f, 20.0f)) * 255.0f + 0.5f);
    }
    mask.cx_ = roi.cx;
    mask.cy_ = roi.cy;
    mask.cos_ = std::cos(roi.rotation);
    mask.sin_ = std::sin(roi.rotation);
    mask.scale_ = roi.size / kLandmarkSize;
  }
  // World landmarks come in the square's orientation: turned back to the
  // camera's.
  const float c = std::cos(roi.rotation);
  const float s = std::sin(roi.rotation);
  for (int i = 0; i < PoseLandmarks::kCount; ++i) {
    const float* w = &world[i * 3];
    pose.world[i][0] = c * w[0] - s * w[1];
    pose.world[i][1] = s * w[0] + c * w[1];
    pose.world[i][2] = w[2];
  }
  float x0, y0, x1, y1;
  roi.ToImage(raw[33 * 5], raw[33 * 5 + 1], kLandmarkSize, x0, y0);
  roi.ToImage(raw[34 * 5], raw[34 * 5 + 1], kLandmarkSize, x1, y1);
  next = Roi::FromPoints(x0, y0, x1, y1);
  return true;
}

void PoseEstimator::KeepSides(Slot& slot, PoseLandmarks& pose, bool fresh) {
  // The pairs that make up a left and right.
  static constexpr int kPairs[][2] = {{1, 4},   {2, 5},   {3, 6},   {7, 8},
                                      {9, 10},  {11, 12}, {13, 14}, {15, 16},
                                      {17, 18}, {19, 20}, {21, 22}, {23, 24},
                                      {25, 26}, {27, 28}, {29, 30}, {31, 32}};
  // The ones that are judged by: the limbs, which move the most.
  static constexpr int kJudged[][2] = {{11, 12}, {13, 14}, {15, 16},
                                       {23, 24}, {25, 26}, {27, 28}};
  if (cvars::kinect_webcam_keep_sides && !fresh && slot.have_previous) {
    auto distance = [&](int now, int before) {
      float sum = 0.0f;
      for (int k = 0; k < 3; ++k) {
        const float d = pose.world[now][k] - slot.previous_world[before][k];
        sum += d * d;
      }
      return std::sqrt(sum);
    };
    float keep = 0.0f;
    float swap = 0.0f;
    float weight = 0.0f;
    for (const auto& pair : kJudged) {
      const int a = pair[0];
      const int b = pair[1];
      // A joint not seen says little of which side it is.
      const float w = std::min(pose.visibility[a], pose.visibility[b]);
      keep += w * (distance(a, a) + distance(b, b));
      swap += w * (distance(a, b) + distance(b, a));
      weight += w * 2.0f;
    }
    if (weight > 0.5f) {
      keep /= weight;
      swap /= weight;
      if (keep > kSidesMinMove && swap < kSidesBetter * keep) {
        for (const auto& pair : kPairs) {
          const int a = pair[0];
          const int b = pair[1];
          std::swap(pose.image[a][0], pose.image[b][0]);
          std::swap(pose.image[a][1], pose.image[b][1]);
          for (int k = 0; k < 3; ++k) {
            std::swap(pose.world[a][k], pose.world[b][k]);
          }
          std::swap(pose.visibility[a], pose.visibility[b]);
          std::swap(pose.presence[a], pose.presence[b]);
        }
      }
    }
  }
  std::memcpy(slot.previous_world, pose.world, sizeof(slot.previous_world));
  slot.have_previous = true;
}

void PoseEstimator::Process(const uint8_t* rgb, int width, int height,
                            size_t stride, int people,
                            PoseLandmarks (&poses)[kMaxPeople],
                            bool (&found)[kMaxPeople]) {
  const Frame frame = {rgb, width, height, stride};
  people = std::clamp(people, 1, kMaxPeople);
  for (int i = 0; i < kMaxPeople; ++i) {
    slots_[i].mask.valid_ = false;
    found[i] = false;
    if (i >= people) {
      slots_[i].tracking = false;
    }
  }
  Roi next;
  // Following the people from the last frame.
  for (int i = 0; i < people; ++i) {
    Slot& slot = slots_[i];
    if (!slot.tracking) {
      continue;
    }
    if (Landmarks(frame, slot.roi, poses[i], next, slot.mask)) {
      slot.roi = next;
      found[i] = true;
      KeepSides(slot, poses[i], false);
    } else {
      slot.tracking = false;
      slot.have_previous = false;
    }
  }
  // Two slots that came to follow the same person: the later lets go.
  if (found[0] && found[1]) {
    const Roi& a = slots_[0].roi;
    const Roi& b = slots_[1].roi;
    if (std::hypot(a.cx - b.cx, a.cy - b.cy) <
        kSameBody * std::min(a.size, b.size)) {
      slots_[1].tracking = false;
      slots_[1].mask.valid_ = false;
      found[1] = false;
    }
  }
  // Else finding them. The first is looked for every frame; a second only
  // every so often, as the detector costs time.
  ++frames_since_search_;
  bool searched_again = false;
  for (int i = 0; i < people; ++i) {
    if (found[i]) {
      continue;
    }
    if (i > 0) {
      if (frames_since_search_ < kSearchEveryFrames) {
        continue;
      }
      searched_again = true;
    }
    Taken taken[kMaxPeople];
    int taken_count = 0;
    for (int j = 0; j < people; ++j) {
      if (found[j]) {
        taken[taken_count++] = {slots_[j].roi.cx, slots_[j].roi.cy,
                                kTakenRadius * slots_[j].roi.size};
      }
    }
    Roi roi;
    if (!Detect(frame, roi, taken, taken_count) ||
        !Landmarks(frame, roi, poses[i], next, slots_[i].mask)) {
      continue;
    }
    slots_[i].roi = next;
    slots_[i].tracking = true;
    found[i] = true;
    KeepSides(slots_[i], poses[i], true);
  }
  if (searched_again) {
    frames_since_search_ = 0;
  }
}

}  // namespace nui
}  // namespace kernel
}  // namespace xe
