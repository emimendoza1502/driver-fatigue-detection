# 6. Deployment

The deployable artefact is `scripts/run_inference.py` on top of
`src/fatigue/inference/`. It takes a video file or a folder of frames and
produces, per frame, the probability that the eyes are closed and that the
driver is yawning, and on top of that a temporal state: alert, drowsy,
warming up or no face. Everything below was run on 2026-09-07 in the
`fatigue-prep` environment.

## 6.1 Design

**Per frame** (`pipeline.py`). MediaPipe FaceLandmarker finds the face;
the two eyes and the mouth are cropped with the same landmark indices and
the same 35% margin as in training, resized to 224 x 224 and scored by the
seed ensembles of the modelling phase (three models per task, probabilities
averaged). Two deliberate differences from the training crops:

- Each eye is cropped on its own and the two probabilities are averaged,
  because the eye training images are single-eye crops.
- Eye boxes are made square around the eye before cropping. The padded
  landmark box of an eye is a thin strip; the training crops are roughly
  square (section 2.2).

A frame without a detected face yields **no estimate**. This is the
decision of the second iteration (7.5): a full-frame fallback would make
the model guess from the scene, and section 7.3 measured that guess at
0.737.

**Over time** (`monitor.py`). A single closed-eye frame is a blink and a
single open-mouth frame may be speech, so the monitor keeps a sliding
window and derives:

| Indicator | Definition | Config (`deployment`) |
|-----------|------------|------------------------|
| PERCLOS | share of frames in the last 60 with P(closed) >= 0.5, over frames that have an estimate | `window_frames`, `eye_closed_threshold` |
| yawn | 15 consecutive frames with P(yawn) >= 0.5; frames without an estimate neither extend nor break the run | `yawn_min_frames`, `yawn_threshold` |
| drowsy | PERCLOS >= 0.3 once the window holds at least 30 estimates, or a yawn in progress | `perclos_drowsy`, `perclos_min_frames` |

Frame counts assume about 30 fps and are the parameters to revisit for
another camera. The PERCLOS threshold is deliberately on the sensitive
side for a demonstration; the road-safety literature uses 0.15 to 0.4
over windows of a minute or more.

**Environment.** Inference needs the landmarker and the models in one
process. TensorFlow 2.18 is the last release that accepts MediaPipe's
protobuf 4, so `environment-preprocessing.yml` pins it and serves both
preprocessing and inference; training keeps the newer TensorFlow of
`environment.yml`. The models saved by Keras 3.15 load unchanged.

**Speed.** 127 ms per 640 x 480 frame for the detector alone on the CPU
of the development laptop, of which the landmarker is 13 ms, the two eye
crops through three models 70 ms and the mouth crop 43 ms; the end-to-end
script, which also decodes the image and updates the monitor, averaged
145 ms per frame on the replays of section 6.2. That is about 7 frames
per second with no batching and no GPU, enough for a monitor that decides
over windows of seconds; a single seed instead of the ensemble would
roughly triple it.

## 6.2 Functional check on the raw sequences

There is no held-out video, so the check replays the raw YawDD frames of
each class in numeric order. Three things must be kept in mind when
reading it: most of these frames were used for training, the sequence is
a concatenation of many clips rather than one drive, and the point is
whether the pipeline behaves as designed, not a performance number.

| Replay | Frames | No face | P(yawn) >= 0.5 | P(closed) >= 0.5 | Time in drowsy | Yawn episodes |
|--------|-------:|--------:|---------------:|-----------------:|---------------:|--------------:|
| yawn    | 723 | 1.9% | 100% | 43% | 97.9% | 3 |
| no_yawn | 725 | 0.6% |   0% | 30% | 47.6% | 0 |

Figures: `inference_yawn.png`, `inference_no_yawn.png` (timelines),
`inference_*_frames.png` (annotated frames with the crops used).

**The mouth branch transfers.** Every yawn frame scores above 0.5 and no
no_yawn frame does; the yawn detector fires throughout the yawn replay
and never on the other one. The 18 frames the preparation phase excluded
for having no detectable face are the "no face" rows: profiles and dark
sunglasses, handled as designed.

**The eye branch does not, on this footage.** Thirty percent of no_yawn
frames are scored as eyes closed, and the per-frame probability flips
between 0 and 1 from one frame to the next (figure
`inference_no_yawn.png`, top panel), which drives PERCLOS over 0.3 for
almost half of the replay. The eye training images are close-up crops
with a median side of 300 px (2.2); in a 640 x 480 driver frame an eye
crop has a median side of 54 px (10th to 90th percentile 41 to 74 px)
before it is upscaled to 224, and several drivers wear glasses or
sunglasses. That is a domain shift the eye model never saw, and it shows.
The mouth crops, at a median 108 px, sit inside the range the mouth model
was trained on, which is why that branch behaves.

## 6.3 What this means for the dissertation

1. **The deployable signal is the yawn branch.** It is trained on the
   deployment domain (the same camera setup), scores 0.94 to 1.00 on
   held-out clips depending on split strictness (7.2), and behaves on the
   replay. The monitor's yawn logic is usable as is.
2. **The eye branch is validated on its own domain only.** Its 0.990 on
   the CEW-style test set (5.2) is real, but it does not carry over to
   small in-car eye crops. Until the eye model is trained or fine-tuned on
   eye crops taken from driver footage, PERCLOS from this model should
   not raise an alarm on its own. A reasonable interim configuration is
   `perclos_drowsy` well above 0.3 or a yawn-only alert; the code
   supports both through `config.yaml`.
3. **The pipeline is honest about what it does not know.** No face means
   no estimate, PERCLOS is withheld until the window is half full, and
   every frame's crops and probabilities are written to a CSV so any
   alarm can be traced back to the pixels that caused it.

## 6.4 Limitations and next steps

- No real driving video was available; the replay is a functional check.
  Recording even a few minutes of held-out video with a known yawn and a
  known eye closure would turn section 6.2 into an evaluation.
- The eye branch needs in-domain data: crops of drivers' eyes from
  frames like these, labelled open/closed, ideally from subjects absent
  from training. With those, the same recipe (4.2) applies unchanged.
- Thresholds and window lengths are frame-based and tuned by inspection,
  not by an ROC over labelled drives.
- Head pose is ignored. Looking down at a phone lowers the eyelids in the
  crop and reads as closed; a pose gate from the same landmarks would be
  the first refinement.
