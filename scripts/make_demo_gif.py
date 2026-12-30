"""Render a short annotated GIF of the fatigue detector, for the README.

    python scripts/make_demo_gif.py <video.mp4 | folder> [--out docs/demo.gif]
        [--every-nth 3] [--source-fps 30] [--width 480] [--limit N]

Every frame goes through the detector and the temporal monitor, exactly as
in run_inference.py, so PERCLOS and the yawn rule see the real frame rate;
only one frame in ``--every-nth`` is drawn into the GIF, which then plays
at real speed (source fps / every-nth). Needs MediaPipe and TensorFlow in
the same environment (fatigue-prep, see docs/06_deployment.md).

Use a recording of yourself: the dataset images are not redistributed.
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path

from fatigue.config import load_config
from fatigue.inference import demo, pipeline, sources
from fatigue.inference import monitor as mon


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="video file or folder of images")
    parser.add_argument("--out", default="docs/demo.gif", help="GIF to write (default: docs/demo.gif)")
    parser.add_argument("--every-nth", type=int, default=3, help="draw one source frame in N into the GIF")
    parser.add_argument("--source-fps", type=float, default=30.0, help="frame rate of the recording")
    parser.add_argument("--width", type=int, default=480, help="GIF width in pixels")
    parser.add_argument("--limit", type=int, default=None, help="stop after N source frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.every_nth < 1:
        raise SystemExit("--every-nth must be at least 1")
    config = load_config()

    print("Loading landmarker and model ensembles ...")
    detector = pipeline.load_detector(config)
    monitor = mon.monitor_from_config(config)

    frames = sources.open_source(args.source)
    if args.limit:
        frames = itertools.islice(frames, args.limit)

    drawn, states, n_source = [], Counter(), 0
    for i, (_, image) in enumerate(frames):
        result = detector.predict_frame(image)
        state = monitor.update(result)
        states[state.state] += 1
        n_source = i + 1
        if i % args.every_nth == 0:
            drawn.append(demo.annotate_frame(image, result.boxes, state, args.width))
        if n_source % 100 == 0:
            print(f"  {n_source} frames")
    if not drawn:
        raise SystemExit("No frames read from the source")

    out = demo.save_gif(drawn, Path(args.out), fps=args.source_fps / args.every_nth)
    size_mb = out.stat().st_size / 1e6
    print(f"\n{len(drawn)} GIF frames from {n_source} source frames; states: {dict(states)}")
    print(f"Saved {out} ({size_mb:.1f} MB)")
    if size_mb > 8:
        print("Over 8 MB: use a shorter clip (--limit), a smaller --width or a larger --every-nth.")


if __name__ == "__main__":
    main()
