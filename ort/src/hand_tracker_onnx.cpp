#include "ht/hand_tracker_onnx.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "ht/anchors.hpp"
#include "ht/association.hpp"
#include "ht/geometry.hpp"
#include "ht/palm_decode.hpp"
#include "ht/roi.hpp"
#include "ht/warp.hpp"

namespace ht {

namespace {

// RAII timer that forwards stage durations to an optional ITimingSink.
// Does nothing (and avoids reading the clock) when `sink` is nullptr.
class ScopedTimer {
 public:
  ScopedTimer(ITimingSink* sink, TimingStage stage)
      : sink_(sink),
        stage_(stage),
        start_(sink != nullptr ? Clock::now() : Clock::time_point{}) {}

  ~ScopedTimer() {
    if (sink_ == nullptr) return;
    const auto end = Clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(end - start_).count();
    sink_->Record(stage_, ms);
  }

  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  using Clock = std::chrono::high_resolution_clock;
  ITimingSink* sink_;
  TimingStage stage_;
  Clock::time_point start_;
};

// Output tensor names, pinned from docs/models.md. These are matched
// exactly rather than sniffed from shapes: a rename means the fetched model
// is not the one this code was written against, which is a hard failure, not
// something to guess around.
constexpr const char* kPalmOutputs[] = {"Identity", "Identity_1"};
// Request all 4 outputs from docs/models.md, including Identity_3 (metric
// world-space landmarks in metres).
constexpr const char* kLandmarkOutputs[] = {"Identity", "Identity_1",
                                            "Identity_2", "Identity_3"};

constexpr int kNumLandmarks = 21;

// Reads a square NHWC [1,S,S,3] input spec and returns S. Throws if the model
// does not have the static shape models.md records.
int SquareInputSide(Ort::Session& session, const char* label) {
  Ort::TypeInfo type_info = session.GetInputTypeInfo(0);
  const std::vector<int64_t> shape =
      type_info.GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 4 || shape[0] != 1 || shape[1] <= 0 ||
      shape[1] != shape[2] || shape[3] != 3) {
    throw std::runtime_error(std::string(label) +
                             ": expected static square NHWC input [1,S,S,3]");
  }
  return static_cast<int>(shape[1]);
}

std::string InputName(Ort::Session& session) {
  Ort::AllocatorWithDefaultOptions allocator;
  return std::string(session.GetInputNameAllocated(0, allocator).get());
}

// Maps one palm detection out of the detector's input-square space into
// frame-normalized space.
//
// DecodePalmDetections reports coordinates normalized to the 192x192 square
// the detector ran on, which is the letterboxed full frame -- NOT the frame
// itself. CropToFrame with that same square ROI is the exact inverse of the
// warp that produced it, so it is what takes those coordinates back to frame
// space before RoiFromPalm (which expects frame-normalized input) sees them.
//
// The box is mapped by its two opposite corners. That is exact only because
// the letterbox square always has rotation 0, so an axis-aligned box in crop
// space stays axis-aligned in frame space; for a rotated ROI it would not be,
// which is why this helper is private to the letterbox path.
PalmDetection PalmToFrameSpace(const PalmDetection& d, const RotatedRect& square,
                               float aspect) {
  PalmDetection out = d;
  const Point2 tl = CropToFrame(square, aspect, Point2{d.box.x, d.box.y});
  const Point2 br = CropToFrame(
      square, aspect, Point2{d.box.x + d.box.w, d.box.y + d.box.h});
  out.box.x = std::fmin(tl.x, br.x);
  out.box.y = std::fmin(tl.y, br.y);
  out.box.w = std::fabs(br.x - tl.x);
  out.box.h = std::fabs(br.y - tl.y);
  for (std::size_t i = 0; i < out.keypoints.size(); ++i) {
    out.keypoints[i] = CropToFrame(square, aspect, d.keypoints[i]);
  }
  return out;
}

// Ruling T8-G: the WarpOptions defaults happen to match what both models
// want, but they are set explicitly at every call site so that a future
// change to the defaults cannot silently move the models' input range or
// channel order. [0,1] range and RGB order are both pinned in models.md.
// Wraps an axis-aligned Rect as a RotatedRect with zero rotation, so that
// AxisAlignedBounds() returns it back unchanged.
RotatedRect Unrotated(const Rect& r) {
  return RotatedRect{Point2{r.x + r.w * 0.5f, r.y + r.h * 0.5f}, r.w, r.h,
                     0.0f};
}

// The rect used to decide "is this detection the hand this slot is already
// tracking", derived from the slot's current landmarks.
//
// MEASURED, and the reason this is NOT simply the slot's crop ROI. The
// association layer compares AxisAlignedBounds(slot.roi) against the palm
// detector's box, so the two must be commensurable extents. The crop ROI is
// not: LandmarkRoiOptions scales by 2.0 and squares on the long side, which
// on the committed fixture inflates it to ~13x the area of the palm box it
// would be compared against (0.206 -> 2.06 vs the box's 0.152). IoU is
// bounded above by the area ratio, so the TRUE pair measured 0.074 -- below
// the 0.3 association threshold, i.e. a correct match was structurally
// impossible and every re-detection stacked a second slot onto a hand that
// was already tracked.
//
// Using the tight bounding box of the same 12-point landmark subset
// MediaPipe's ROI calculator uses (fingertips excluded) makes the comparison
// like-for-like. Measured on the two-hand composite: 0.557 / 0.597 for the
// true pairs and 0.000 / 0.000 for the false pairs -- a clean separation
// either side of 0.3. (Comparing inflated ROI to inflated ROI also clears the
// threshold, but at 0.887 true vs 0.239 false it leaves only 0.06 of margin
// on the false side, because two 2.6x-scaled ROIs overlap heavily even for
// different hands. The tight boxes are the safer signal.)
Rect TightLandmarkBox(const std::array<Point2, kNumLandmarks>& lm,
                      const LandmarkRoiOptions& o) {
  std::array<Point2, kMaxBboxIndices> subset{};
  for (int i = 0; i < o.bbox_index_count; ++i) {
    subset[static_cast<std::size_t>(i)] =
        lm[static_cast<std::size_t>(o.bbox_indices[static_cast<std::size_t>(i)])];
  }
  return BoundingBox(subset.data(), static_cast<std::size_t>(o.bbox_index_count));
}

WarpOptions ModelWarpOptions(int side) {
  WarpOptions o;
  o.side = side;
  o.scale = 1.0f / 255.0f;
  o.bias = 0.0f;
  o.output_rgb = true;
  return o;
}

}  // namespace

class HandTrackerOnnx::Impl {
 public:
  Impl(const HandTrackerConfig& config, ITimingSink* timing)
      : config_(config),
        timing_(timing),
        env_(ORT_LOGGING_LEVEL_WARNING, "ht_hand_tracker"),
        session_options_(MakeSessionOptions(config)),
        palm_session_(env_, config.palm_model_path.c_str(), session_options_),
        landmark_session_(env_, config.landmark_model_path.c_str(),
                          session_options_),
        memory_info_(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
        palm_input_name_(InputName(palm_session_)),
        landmark_input_name_(InputName(landmark_session_)),
        palm_side_(SquareInputSide(palm_session_, "palm model")),
        landmark_side_(SquareInputSide(landmark_session_, "landmark model")),
        // Anchors are a pure function of the model's fixed geometry, so they
        // are generated exactly once here. Regenerating 2016 anchors per
        // frame would put a few thousand float ops and a heap allocation on
        // the detection path for no benefit.
        anchors_(GenerateAnchors(PalmAnchorOptions())),
        palm_roi_opts_(DefaultPalmRoiOptions()),
        landmark_roi_opts_(DefaultLandmarkRoiOptions()) {
    // max_hands is honoured for real, one TrackSlot per hand.
    if (config.max_hands < 1) {
      throw std::invalid_argument("HandTrackerOnnx: max_hands must be >= 1");
    }
    if (config.redetect_interval < 1) {
      throw std::invalid_argument(
          "HandTrackerOnnx: redetect_interval must be >= 1");
    }
    // The upper bound is not arbitrary and not a policy choice: it is derived
    // from the association layer. AssignDetectionsToSlots considers only the
    // first kMaxAssociationEntries slots AND the first kMaxAssociationEntries
    // detections, silently ignoring the rest. Since max_results below asks
    // the decoder for up to 2*max_hands - 1 detections, keeping
    // 2*max_hands - 1 <= kMaxAssociationEntries is what guarantees no slot
    // and no detection is ever dropped unseen. Rejecting loudly beats
    // misassociating quietly.
    if (static_cast<std::size_t>(2 * config.max_hands - 1) >
        kMaxAssociationEntries) {
      throw std::invalid_argument(
          "HandTrackerOnnx: max_hands exceeds what the association layer can "
          "handle (2*max_hands-1 must be <= " +
          std::to_string(kMaxAssociationEntries) + ")");
    }

    slots_.assign(static_cast<std::size_t>(config.max_hands), Slot{});
    assoc_slots_.reserve(slots_.size());
    out_slot_indices_.reserve(slots_.size());
    out_dropped_.reserve(slots_.size());

    palm_decode_opts_ = PalmDecodeDefaults();
    // How many detections the decoder is asked for. This is HEADROOM, not a
    // necessity -- CORRECTING an earlier rationale here that claimed
    // max_hands could starve a free slot.
    //
    // The starvation argument does not hold. AssignDetectionsToSlots matches
    // each slot to AT MOST ONE detection, so k live slots can absorb at most
    // k of the top-scoring detections. With f = max_hands - k free slots,
    // asking for max_hands = k + f detections leaves at least f unmatched,
    // which is exactly enough to fill every free slot. max_hands alone
    // therefore already suffices.
    //
    // 2*max_hands - 1 is kept anyway, conservatively: the decoder's cap is
    // applied to the post-NMS list in descending score order, so extra
    // entries cost only a few float comparisons in the association loop,
    // while being one short costs a dropped hand. It also leaves slack for a
    // future policy that does not discard a matched detection outright (e.g.
    // one that refreshes a live slot's ROI from it). It is a tracking-policy
    // number, not a model parameter -- models.md records no
    // max_num_detections.
    palm_decode_opts_.max_results = 2 * config.max_hands - 1;

    // The palm input size is PINNED at 192, not adapted to whatever model is
    // loaded. Adapting is not actually achievable: the decode scales
    // (x/y/w/h_scale, palm_decode.cpp) and the whole anchor grid
    // (PalmAnchorOptions' strides {8,16,16,16} and min/max_scale) are tied to
    // this specific network's architecture, and a differently-sized palm
    // model would need a stride list that cannot be derived from its input
    // shape. Every one of those values is pinned verbatim from
    // docs/models.md. Note that PalmDecodeOptions::input_w/input_h are
    // read by nobody -- DecodePalmDetections never touches them -- so setting
    // them from the model would have looked adaptive while changing nothing.
    //
    // So instead of faking adaptivity, this asserts the pin: a swapped model
    // fails loudly at construction rather than decoding silent nonsense.
    if (palm_side_ != palm_decode_opts_.input_w ||
        palm_side_ != palm_decode_opts_.input_h) {
      throw std::runtime_error(
          "palm model input side is " + std::to_string(palm_side_) +
          ", but the decode scales and anchor grid are pinned to " +
          std::to_string(palm_decode_opts_.input_w) +
          " (docs/models.md). This code does not support a resized palm "
          "model.");
    }

    ValidatePalmOutputs();

    palm_input_.resize(static_cast<std::size_t>(palm_side_) * palm_side_ * 3u);
    landmark_input_.resize(static_cast<std::size_t>(landmark_side_) *
                           landmark_side_ * 3u);
    palm_input_shape_ = {1, palm_side_, palm_side_, 3};
    landmark_input_shape_ = {1, landmark_side_, landmark_side_, 3};
  }

  void Process(const ImageView& frame, std::int64_t timestamp_us,
               std::vector<HandObservation>& out) {
    out.clear();
    out_slot_indices_.clear();
    ScopedTimer total(timing_, TimingStage::Total);

    const float aspect =
        static_cast<float>(frame.width) / static_cast<float>(frame.height);

    // ORDER MATTERS, and it is Task 8's order, generalized: the decision to
    // run the detector is made from the slot state at frame ENTRY, before any
    // landmark model runs. So a slot that dies to low presence during THIS
    // frame re-triggers detection on the NEXT frame, not on this one
    // (ruling T10-F; HandTracker.ReDetectsAfterHandDisappears pins the same
    // ordering for the single-hand case).
    //
    // Empty scenes (no active slots) detect immediately on every frame. When
    // some slots are active and others are free, re-detection runs once every
    // `config_.redetect_interval` frames so single-hand tracking with
    // max_hands > 1 avoids paying palm-detection overhead on every frame.
    if (!AnySlotActive()) {
      DetectAndFillFreeSlots(frame, aspect);
      frames_until_redetect_ = (AnySlotActive() && AnySlotInactive())
                                   ? (config_.redetect_interval - 1)
                                   : 0;
    } else if (AnySlotInactive()) {
      if (frames_until_redetect_ == 0) {
        DetectAndFillFreeSlots(frame, aspect);
        frames_until_redetect_ =
            AnySlotInactive() ? (config_.redetect_interval - 1) : 0;
      } else {
        --frames_until_redetect_;
      }
    } else {
      frames_until_redetect_ = 0;
    }

    for (std::size_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].t.active) continue;
      RunLandmarksForSlot(i, frame, aspect, timestamp_us, out);
    }

    if (out.size() > 1) {
      SuppressDuplicateSlots(aspect, out);
    }
  }

  void Reset() {
    for (Slot& s : slots_) s = Slot{};
    frames_until_redetect_ = 0;
  }

 private:
  static Ort::SessionOptions MakeSessionOptions(
      const HandTrackerConfig& config) {
    Ort::SessionOptions o;
    // Set explicitly from config rather than left at ORT's default, so timings
    // are reproducible and callers can vary thread count deliberately.
    o.SetIntraOpNumThreads(std::max(1, config.intra_op_threads));
    return o;
  }

  // Checks that the palm model's anchor-count dimension agrees with the
  // anchor grid we generated. These must line up row-for-row or every decoded
  // box is nonsense, and the failure would otherwise be silent.
  void ValidatePalmOutputs() {
    Ort::TypeInfo type_info = palm_session_.GetOutputTypeInfo(0);
    const std::vector<int64_t> shape =
        type_info.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[2] != 18 ||
        shape[1] != static_cast<int64_t>(anchors_.size())) {
      throw std::runtime_error(
          "palm model output 0 shape does not match the generated anchor grid "
          "(expected [1," +
          std::to_string(anchors_.size()) + ",18])");
    }
  }

  bool AnySlotActive() const {
    for (const Slot& s : slots_) {
      if (s.t.active) return true;
    }
    return false;
  }

  bool AnySlotInactive() const {
    for (const Slot& s : slots_) {
      if (!s.t.active) return true;
    }
    return false;
  }

  // Index of the first inactive slot, or -1 if every slot is taken. Returning
  // -1 is exactly the max_hands cap: once all slots are live, any remaining
  // unmatched detection is dropped.
  int FirstFreeSlot() const {
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      if (!slots_[i].t.active) return static_cast<int>(i);
    }
    return -1;
  }

  // Runs the palm detector ONCE over the whole frame and seeds every free
  // slot from the detections that do not already belong to a live slot.
  //
  // Ruling T10-C: "once over the whole frame" is the literal behaviour. This
  // is not scoped to the region where a hand went missing and it is not run
  // once per free slot -- the detector has no notion of which hand is
  // missing. Rejecting the hands we are already tracking is done afterwards,
  // by the association layer, which is the only part of the pipeline that
  // knows where the live slots are.
  void DetectAndFillFreeSlots(const ImageView& frame, float aspect) {
    // Ruling T8-B: letterbox, not stretch. A full-frame rect squared on its
    // long side makes the short axis overhang the frame; the warp zero-fills
    // those samples (BORDER_ZERO), and 0 is inside the model's [0,1] input
    // range. models.md records the palm score rising 0.805 -> 0.907 on this
    // fixture when the stretch was replaced by exactly this letterbox.
    const RotatedRect full_frame{Point2{0.5f, 0.5f}, 1.0f, 1.0f, 0.0f};
    const RotatedRect square = SquareLong(full_frame, aspect);

    {
      ScopedTimer s(timing_, TimingStage::Preprocess);
      WarpToTensorNhwc(frame, square, ModelWarpOptions(palm_side_),
                       palm_input_.data());
    }

    {
      // Ruling T8-A: ScopedTimer only (one Record() call per invocation).
      ScopedTimer s(timing_, TimingStage::PalmDetect);

      const char* input_names[] = {palm_input_name_.c_str()};
      Ort::Value input = Ort::Value::CreateTensor<float>(
          memory_info_, palm_input_.data(), palm_input_.size(),
          palm_input_shape_.data(), palm_input_shape_.size());

      std::vector<Ort::Value> outputs =
          palm_session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                            kPalmOutputs, 2);

      // Out-param form, into a member buffer: the by-value overload would
      // heap-allocate its result on every frame the detector runs, which
      // with an empty slot is every frame (ruling T10-D).
      DecodePalmDetections(outputs[0].GetTensorData<float>(),
                           outputs[1].GetTensorData<float>(), anchors_,
                           palm_decode_opts_, detections_);
    }

    if (detections_.empty()) return;

    // Association runs entirely in FRAME-normalized space (association.hpp,
    // ruling T9-A); DecodePalmDetections reports the detector's 192x192
    // input-square space. Mapping first is mandatory, not cosmetic: on this
    // path the frame is never square, so feeding detector-space boxes to
    // AssignDetectionsToSlots would misassociate silently.
    framed_.clear();
    for (const PalmDetection& d : detections_) {
      framed_.push_back(PalmToFrameSpace(d, square, aspect));
    }

    // The association layer takes a flat std::vector<TrackSlot>, so mirror
    // the slots' association halves into one. Rebuilt from slots_ on every
    // detect frame rather than kept in sync incrementally: there is exactly
    // one place the mirror can be wrong, and it is this loop.
    assoc_slots_.clear();
    for (const Slot& s : slots_) assoc_slots_.push_back(s.t);

    {
      ScopedTimer s(timing_, TimingStage::Associate);
      // The REAL frame aspect, never a hardcoded constant (association.hpp).
      //
      // HONEST NOTE, so nobody "proves" this argument is dead: replacing
      // `aspect` with 1.0f here leaves the entire suite green, and that is a
      // mathematical identity rather than a gap in the tests. Every rect we
      // put in assoc_slots_ carries rotation 0, and AxisAlignedBounds scales
      // the x half-extent by `aspect` and then divides it back out again, so
      // for an unrotated rect the parameter cancels exactly. It stops
      // cancelling the moment a rotated rect is passed -- which is precisely
      // what a future change to the association rect would do -- and these
      // frames are 2.67:1, nowhere near square. Pass the real value.
      //
      // Out-param form, into a member buffer. This block is a MEASURED
      // stage, so an allocation here is charged to TimingStage::Associate's
      // reported time; the by-value overload put exactly one there.
      AssignDetectionsToSlots(assoc_slots_, framed_, aspect,
                              kDefaultAssociationIou, assignment_);
    }

    for (std::size_t i = 0; i < assignment_.size(); ++i) {
      // Matched to a slot that is already tracking this hand: DISCARD. Using
      // it would stack a second slot onto a hand we already have, and the
      // genuinely untracked hand would never get a slot.
      if (assignment_[i] >= 0) continue;

      const int free_slot = FirstFreeSlot();
      if (free_slot < 0) break;  // max_hands reached.

      Slot& slot = slots_[static_cast<std::size_t>(free_slot)];
      slot.crop_roi = RoiFromPalm(framed_[i], aspect, palm_roi_opts_);
      // Seed the association rect from the detection box, which is already
      // the right KIND of rect (tight and axis-aligned) to compare against
      // future detections. This is belt-and-braces rather than load-bearing
      // today: the landmark pass further down this same frame overwrites it
      // with the tight landmark box, and if that pass instead deactivates the
      // slot the value is never read. It exists so a slot is never
      // simultaneously `active` and carrying a stale or zero rect, which is
      // what the association layer would silently match against if the order
      // of the two passes ever changed.
      slot.t.roi = Unrotated(framed_[i].box);
      // Ruling T9-C: track ids come from the process-global, atomic
      // NextTrackId() (association.hpp), so tracks from different slots and
      // different tracker instances never collide on id.
      slot.t.id = NextTrackId();
      // `handedness` and `misses` are TrackSlot invariant upkeep: they are
      // maintained so the struct is never stale -- in particular `misses` is
      // NOT a miss-tolerance mechanism; there is none, a slot dies the first
      // frame its presence drops below min_presence.
      slot.t.handedness = Handedness::Unknown;
      slot.t.misses = 0;
      slot.t.active = true;
      slot.has_handedness_ema = false;
      slot.handedness_ema = 0.5f;
    }
  }

  void RunLandmarksForSlot(std::size_t slot_index, const ImageView& frame,
                           float aspect, std::int64_t timestamp_us,
                           std::vector<HandObservation>& out) {
    Slot& slot = slots_[slot_index];
    {
      ScopedTimer s(timing_, TimingStage::Preprocess);
      WarpToTensorNhwc(frame, slot.crop_roi, ModelWarpOptions(landmark_side_),
                       landmark_input_.data());
    }

    std::array<Point2, kNumLandmarks> landmarks{};
    std::array<float, kNumLandmarks> landmark_z{};
    std::array<Point3, kNumLandmarks> world_landmarks{};
    float presence = 0.0f;
    float handedness_score = 0.0f;

    {
      ScopedTimer s(timing_, TimingStage::Landmark);

      const char* input_names[] = {landmark_input_name_.c_str()};
      Ort::Value input = Ort::Value::CreateTensor<float>(
          memory_info_, landmark_input_.data(), landmark_input_.size(),
          landmark_input_shape_.data(), landmark_input_shape_.size());

      std::vector<Ort::Value> outputs = landmark_session_.Run(
          Ort::RunOptions{nullptr}, input_names, &input, 1, kLandmarkOutputs,
          4);

      const float* raw = outputs[0].GetTensorData<float>();
      // Ruling T8-D: Identity_1 and Identity_2 are ALREADY probabilities --
      // the model's own head applies the sigmoid (models.md "Activation").
      // Applying another one here would turn 0.95 into 0.72, a silent
      // accuracy bug. Contrast the palm detector, whose scores ARE logits and
      // whose sigmoid lives inside DecodePalmDetections.
      presence = outputs[1].GetTensorData<float>()[0];
      handedness_score = outputs[2].GetTensorData<float>()[0];
      const float* raw_world = outputs[3].GetTensorData<float>();

      // Ruling T8-C: output 0 is 21 x (x, y, z) with x and y in PIXELS
      // relative to the model's own 224x224 input, not normalized. Dividing
      // by the input side gives crop-normalized 0..1 coordinates; z uses the
      // same pixel scale and is scaled to frame width (`slot.crop_roi.w`).
      const float inv_side = 1.0f / static_cast<float>(landmark_side_);
      const float cos_r = std::cos(slot.crop_roi.rotation_rad);
      const float sin_r = std::sin(slot.crop_roi.rotation_rad);
      for (int i = 0; i < kNumLandmarks; ++i) {
        const Point2 in_crop{raw[i * 3 + 0] * inv_side,
                             raw[i * 3 + 1] * inv_side};
        landmarks[static_cast<std::size_t>(i)] =
            CropToFrame(slot.crop_roi, aspect, in_crop);
        landmark_z[static_cast<std::size_t>(i)] =
            (raw[i * 3 + 2] * inv_side) * slot.crop_roi.w;

        const float wx = raw_world[i * 3 + 0];
        const float wy = raw_world[i * 3 + 1];
        const float wz = raw_world[i * 3 + 2];
        world_landmarks[static_cast<std::size_t>(i)] =
            Point3{wx * cos_r - wy * sin_r, wx * sin_r + wy * cos_r, wz};
      }
    }

    if (presence < config_.min_presence) {
      // THIS hand is gone (or this slot's ROI drifted off it). Only this
      // slot is dropped -- the other slots' tracks are independent and must
      // survive. The freed slot makes the next frame run the detector again.
      slot.t.active = false;
      // Invariant upkeep only: deactivation is immediate and unconditional on
      // the first sub-threshold presence.
      ++slot.t.misses;
      return;
    }

    HandObservation obs{};
    obs.track_id = slot.t.id;
    // MediaPipe's handedness.txt maps 0 -> Left, 1 -> Right assuming a
    // mirrored (selfie-view) image (verified from mediapipe handedness.txt and
    // opencv_zoo mp_handpose.py). Complement for un-mirrored frames so reported
    // handedness always refers to the user's physical hand, and smooth per slot
    // with an EMA + hysteresis band so single-frame noise near 0.5 does not
    // flicker the label.
    const float right_prob =
        config_.input_mirrored ? handedness_score : (1.0f - handedness_score);
    constexpr float kHandednessAlpha = 0.35f;
    constexpr float kHandednessLow = 0.40f;
    constexpr float kHandednessHigh = 0.60f;
    if (!slot.has_handedness_ema) {
      slot.handedness_ema = right_prob;
      slot.has_handedness_ema = true;
      slot.t.handedness =
          (right_prob >= 0.5f) ? Handedness::Right : Handedness::Left;
    } else {
      slot.handedness_ema =
          kHandednessAlpha * right_prob +
          (1.0f - kHandednessAlpha) * slot.handedness_ema;
      if (slot.t.handedness == Handedness::Right &&
          slot.handedness_ema < kHandednessLow) {
        slot.t.handedness = Handedness::Left;
      } else if (slot.t.handedness == Handedness::Left &&
                 slot.handedness_ema > kHandednessHigh) {
        slot.t.handedness = Handedness::Right;
      } else if (slot.t.handedness == Handedness::Unknown) {
        slot.t.handedness =
            (slot.handedness_ema >= 0.5f) ? Handedness::Right : Handedness::Left;
      }
    }
    obs.handedness = slot.t.handedness;
    // Confidence in the chosen class, clamped to [0.5, 1] inside the
    // hysteresis band so it stays consistent with the latched label.
    const float chosen_prob = (obs.handedness == Handedness::Right)
                                  ? slot.handedness_ema
                                  : (1.0f - slot.handedness_ema);
    obs.handedness_score = std::min(1.0f, std::max(0.5f, chosen_prob));
    obs.presence = presence;
    obs.landmarks = landmarks;
    obs.landmark_z = landmark_z;
    obs.world_landmarks = world_landmarks;
    obs.timestamp_us = timestamp_us;
    out.push_back(obs);
    out_slot_indices_.push_back(slot_index);

    // Seed THIS slot's next-frame crop ROI from its own landmarks, which is
    // what lets the detector be skipped entirely while every slot holds, and
    // refresh the tight association rect squared on its long side in pixel
    // space so flat/horizontal hands stay commensurable with palm boxes.
    slot.crop_roi = RoiFromLandmarks(landmarks, aspect, landmark_roi_opts_);
    slot.t.roi = SquareLong(
        Unrotated(TightLandmarkBox(landmarks, landmark_roi_opts_)), aspect);
  }

  static float PalmScale(const std::array<Point2, kNumLandmarks>& lm,
                         float aspect) {
    const float dx = (lm[9].x - lm[0].x) * aspect;
    const float dy = lm[9].y - lm[0].y;
    return std::max(std::hypot(dx, dy), 1e-4f);
  }

  static float MeanLandmarkDistance(
      const std::array<Point2, kNumLandmarks>& a,
      const std::array<Point2, kNumLandmarks>& b, float aspect) {
    float sum = 0.0f;
    for (int k = 0; k < kNumLandmarks; ++k) {
      const float dx = (a[k].x - b[k].x) * aspect;
      const float dy = a[k].y - b[k].y;
      sum += std::hypot(dx, dy);
    }
    return sum / static_cast<float>(kNumLandmarks);
  }

  // Prevents two slots from remaining stacked on the same physical hand when
  // pre-landmark box association misses (e.g. flat side-view hands). Keeps the
  // older track (smaller track_id) and deactivates the duplicate slot.
  void SuppressDuplicateSlots(float aspect, std::vector<HandObservation>& out) {
    constexpr float kDuplicateBoxIou = 0.50f;
    constexpr float kDuplicateMeanDistRatio = 0.35f;

    const std::size_t n = out.size();
    out_dropped_.assign(n, 0);

    for (std::size_t i = 0; i < n; ++i) {
      if (out_dropped_[i] != 0) continue;
      const Rect box_i =
          BoundingBox(out[i].landmarks.data(), kNumLandmarks);
      const float scale_i = PalmScale(out[i].landmarks, aspect);

      for (std::size_t j = i + 1; j < n; ++j) {
        if (out_dropped_[j] != 0) continue;
        const Rect box_j =
            BoundingBox(out[j].landmarks.data(), kNumLandmarks);
        const float box_iou = IoU(box_i, box_j);
        const float min_scale =
            std::min(scale_i, PalmScale(out[j].landmarks, aspect));
        const float mean_dist =
            MeanLandmarkDistance(out[i].landmarks, out[j].landmarks, aspect);

        if (box_iou > kDuplicateBoxIou ||
            mean_dist < kDuplicateMeanDistRatio * min_scale) {
          const bool keep_i =
              (out[i].track_id < out[j].track_id) ||
              (out[i].track_id == out[j].track_id &&
               out[i].presence >= out[j].presence);
          const std::size_t dup = keep_i ? j : i;
          out_dropped_[dup] = 1;
          slots_[out_slot_indices_[dup]].t.active = false;
          if (!keep_i) break;
        }
      }
    }

    std::size_t write = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (out_dropped_[i] == 0) {
        if (write != i) out[write] = out[i];
        ++write;
      }
    }
    out.resize(write);
  }

  HandTrackerConfig config_;
  ITimingSink* timing_;

  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::Session palm_session_;
  Ort::Session landmark_session_;
  Ort::MemoryInfo memory_info_;

  std::string palm_input_name_;
  std::string landmark_input_name_;
  int palm_side_;
  int landmark_side_;

  std::vector<Anchor> anchors_;
  PalmRoiOptions palm_roi_opts_;
  LandmarkRoiOptions landmark_roi_opts_;
  PalmDecodeOptions palm_decode_opts_{};

  // Input staging buffers, sized once in the constructor so no per-frame
  // allocation happens on either model path.
  std::vector<float> palm_input_;
  std::vector<float> landmark_input_;
  std::vector<int64_t> palm_input_shape_;
  std::vector<int64_t> landmark_input_shape_;

  // One slot per tracked hand. The two rectangles are deliberately distinct
  // and must not be collapsed into one:
  //   - `t.roi` (the TrackSlot the association layer sees) is a TIGHT,
  //     unrotated extent, commensurable with a palm detection box.
  //   - `crop_roi` is MediaPipe's inflated, rotated ROI, which is what the
  //     landmark model is actually cropped from.
  // See TightLandmarkBox for the measurements behind the split.
  struct Slot {
    TrackSlot t{};
    RotatedRect crop_roi{};
    bool has_handedness_ema = false;
    float handedness_ema = 0.5f;
  };

  // Tracking state: exactly one slot per hand, sized once from
  // config.max_hands and never resized, so the cap is structural rather than
  // a comparison someone can forget.
  std::vector<Slot> slots_;
  // Scratch buffers for the detection path, members so that after the first
  // detect frame they are reused at their existing capacity rather than
  // reallocated. All four are cleared/assigned at the top of each use, so
  // nothing carries over between frames.
  //
  // WHAT STILL ALLOCATES PER FRAME, stated honestly rather than claimed
  // away:
  //
  //   1. `std::vector<Ort::Value> outputs` in both DetectAndFillFreeSlots
  //      and RunLandmarksForSlot -- the landmark one once PER HAND, per
  //      frame. This is inherent to Ort::Session::Run's signature, which
  //      returns its outputs by value; removing it means switching to the
  //      pre-allocated-output Run overload, which is a separate change with
  //      its own correctness surface. Left as is, deliberately.
  //   2. Inside DecodePalmDetections: its `candidates` vector (reserved to
  //      the full 2016-anchor count) and the `consumed` std::vector<bool>.
  //      Those are palm_decode.cpp's internals, not this file's to hoist.
  //
  // Everything else on the per-frame path -- the detection list, the
  // frame-space mapping, the association slot mirror and the assignment
  // result -- is allocation-free in steady state.
  std::vector<PalmDetection> detections_;
  std::vector<PalmDetection> framed_;
  std::vector<TrackSlot> assoc_slots_;
  std::vector<int> assignment_;
  std::vector<std::size_t> out_slot_indices_;
  std::vector<std::uint8_t> out_dropped_;
  int frames_until_redetect_ = 0;
};

HandTrackerOnnx::HandTrackerOnnx(const HandTrackerConfig& config,
                                 ITimingSink* timing)
    : impl_(new Impl(config, timing)) {}

HandTrackerOnnx::~HandTrackerOnnx() = default;

void HandTrackerOnnx::Process(const ImageView& frame,
                              std::int64_t timestamp_us,
                              std::vector<HandObservation>& out) {
  impl_->Process(frame, timestamp_us, out);
}

void HandTrackerOnnx::Reset() { impl_->Reset(); }

}  // namespace ht
