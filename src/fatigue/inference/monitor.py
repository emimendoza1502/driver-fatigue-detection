"""Temporal logic on top of per-frame probabilities.

A single closed-eye frame is a blink; a single open-mouth frame may be
speech. Fatigue is a pattern over time, so the monitor keeps a sliding
window of frame results and derives two indicators:

* **PERCLOS**: the proportion of frames in the window whose eyes are
  judged closed (P(closed) >= ``eye_closed_threshold``). Frames with no
  estimate are left out of both numerator and denominator.
* **Yawn**: ``yawn_min_frames`` consecutive frames with P(yawn) >=
  ``yawn_threshold``.

The state is ``"alert"``, ``"drowsy"`` (PERCLOS at or above
``perclos_drowsy`` once the window holds at least ``perclos_min_frames``
estimates, or a yawn in progress), ``"warming_up"`` while there are too
few estimates for PERCLOS to mean anything, or ``"no_face"`` when the
window holds no estimate at all. The thresholds live in ``config.yaml``
under ``deployment``.
"""

from collections import deque
from dataclasses import dataclass

from fatigue.inference.pipeline import FrameResult

STATE_ALERT = "alert"
STATE_DROWSY = "drowsy"
STATE_WARMING_UP = "warming_up"
STATE_NO_FACE = "no_face"


@dataclass
class MonitorState:
    frame_index: int
    state: str
    perclos: float          # NaN when the window has no estimates
    yawning: bool
    n_estimates: int        # frames with an estimate in the window
    eye_prob: float
    mouth_prob: float


class FatigueMonitor:
    def __init__(self, window_frames: int, eye_closed_threshold: float, perclos_drowsy: float,
                 yawn_threshold: float, yawn_min_frames: int, perclos_min_frames: int = 1):
        if window_frames < 1 or yawn_min_frames < 1 or perclos_min_frames < 1:
            raise ValueError("window_frames, yawn_min_frames and perclos_min_frames must be at least 1")
        if perclos_min_frames > window_frames:
            raise ValueError("perclos_min_frames cannot exceed window_frames")
        self.window_frames = window_frames
        self.eye_closed_threshold = eye_closed_threshold
        self.perclos_drowsy = perclos_drowsy
        self.yawn_threshold = yawn_threshold
        self.yawn_min_frames = yawn_min_frames
        self.perclos_min_frames = perclos_min_frames
        self._window: deque[FrameResult] = deque(maxlen=window_frames)
        self._yawn_run = 0
        self._index = -1

    def reset(self) -> None:
        self._window.clear()
        self._yawn_run = 0
        self._index = -1

    def update(self, result: FrameResult) -> MonitorState:
        self._index += 1
        self._window.append(result)

        if result.has_estimate and result.mouth_prob >= self.yawn_threshold:
            self._yawn_run += 1
        elif result.has_estimate:
            self._yawn_run = 0
        # A frame without an estimate neither extends nor breaks a yawn run.

        estimates = [r for r in self._window if r.has_estimate]
        if estimates:
            closed = sum(r.eye_prob >= self.eye_closed_threshold for r in estimates)
            perclos = closed / len(estimates)
        else:
            perclos = float("nan")

        yawning = self._yawn_run >= self.yawn_min_frames
        perclos_ready = len(estimates) >= self.perclos_min_frames
        if not estimates:
            state = STATE_NO_FACE
        elif yawning or (perclos_ready and perclos >= self.perclos_drowsy):
            state = STATE_DROWSY
        elif not perclos_ready:
            state = STATE_WARMING_UP
        else:
            state = STATE_ALERT
        return MonitorState(self._index, state, perclos, yawning, len(estimates),
                            result.eye_prob, result.mouth_prob)


def monitor_from_config(config: dict) -> FatigueMonitor:
    d = config["deployment"]
    return FatigueMonitor(d["window_frames"], d["eye_closed_threshold"], d["perclos_drowsy"],
                          d["yawn_threshold"], d["yawn_min_frames"], d.get("perclos_min_frames", 1))
