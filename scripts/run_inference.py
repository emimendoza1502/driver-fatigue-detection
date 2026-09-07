"""Deployment: run the fatigue detector over a video or a folder of frames.

    python scripts/run_inference.py <video.mp4 | folder> [--name demo] [--every-nth 1] [--limit N]

A folder is replayed in numeric filename order (the raw YawDD frames are
numbered), a video frame by frame. Writes ``outputs/results/inference_<name>.csv``
(one row per frame), ``outputs/figures/inference_<name>.png`` (timeline)
and ``outputs/figures/inference_<name>_frames.png`` (annotated frames), and
prints a summary. Needs MediaPipe and TensorFlow in the same environment
(see docs/06_deployment.md).
"""

import argparse
import itertools
import time
from pathlib import Path

import pandas as pd

from fatigue.config import ensure_output_dirs, load_config
from fatigue.inference import monitor as mon
from fatigue.inference import pipeline, plots, sources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="video file or folder of images")
    parser.add_argument("--name", default=None, help="label for the output files (default: source name)")
    parser.add_argument("--every-nth", type=int, default=1, help="keep one video frame in N")
    parser.add_argument("--limit", type=int, default=None, help="stop after N frames")
    parser.add_argument("--examples", type=int, default=8, help="annotated frames to save")
    return parser.parse_args()


def summarise(timeline: pd.DataFrame) -> dict:
    states = timeline["state"].value_counts(normalize=True)
    yawn_runs = int((timeline["yawning"].astype(int).diff().fillna(timeline["yawning"].astype(int)) == 1).sum())
    return {
        "frames": len(timeline),
        "share_no_face": float((timeline["status"] == pipeline.STATUS_NO_FACE).mean()),
        "share_alert": float(states.get(mon.STATE_ALERT, 0.0)),
        "share_drowsy": float(states.get(mon.STATE_DROWSY, 0.0)),
        "yawn_episodes": yawn_runs,
        "mean_eye_prob": float(timeline["eye_prob"].mean()),
        "mean_mouth_prob": float(timeline["mouth_prob"].mean()),
        "max_perclos": float(timeline["perclos"].max()),
    }


def main() -> None:
    args = parse_args()
    config = load_config()
    ensure_output_dirs(config)
    paths = {k: Path(v) for k, v in config["paths"].items()}
    name = args.name or Path(args.source).stem

    print("Loading landmarker and model ensembles ...")
    detector = pipeline.load_detector(config)
    monitor = mon.monitor_from_config(config)

    frames = sources.open_source(args.source, args.every_nth)
    if args.limit:
        frames = itertools.islice(frames, args.limit)

    rows = []
    # Example frames for the annotated figure: a bounded, evenly spaced
    # sample, so a long video does not have to fit in memory.
    kept = sources.StridedBuffer(capacity=max(2, 4 * args.examples))
    started = time.time()
    for i, (key, image) in enumerate(frames):
        result = detector.predict_frame(image)
        state = monitor.update(result)
        rows.append({"frame": i, "key": key, "status": result.status, "eye_prob": result.eye_prob,
                     "left_eye_prob": result.left_eye_prob, "right_eye_prob": result.right_eye_prob,
                     "mouth_prob": result.mouth_prob, "perclos": state.perclos, "yawning": state.yawning,
                     "state": state.state})
        kept.push((i, image, result.boxes, state))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} frames, {(time.time() - started) / (i + 1) * 1000:.0f} ms/frame")
    elapsed = time.time() - started
    if not rows:
        raise SystemExit("No frames read from the source")

    timeline = pd.DataFrame(rows)
    timeline.to_csv(paths["results"] / f"inference_{name}.csv", index=False)
    summary = summarise(timeline)
    summary["ms_per_frame"] = elapsed / len(timeline) * 1000

    print(f"\n== Summary for {name} ==")
    for key, value in summary.items():
        print(f"{key:>16}: {value:.3f}" if isinstance(value, float) else f"{key:>16}: {value}")

    plots.plot_timeline(timeline, config["deployment"], paths["figures"] / f"inference_{name}.png",
                        f"Inference on {name}")
    examples = []
    for idx, image, boxes, state in kept.sample(args.examples):
        caption = (f"frame {idx}: {state.state}, PERCLOS {state.perclos:.2f}\n"
                   f"P(closed) {state.eye_prob:.2f}, P(yawn) {state.mouth_prob:.2f}")
        examples.append((image, boxes, caption))
    plots.plot_annotated_frames(examples, paths["figures"] / f"inference_{name}_frames.png")
    print(f"\nTimeline saved to {paths['results'] / f'inference_{name}.csv'}")
    print(f"Figures saved to {paths['figures']}")


if __name__ == "__main__":
    main()
