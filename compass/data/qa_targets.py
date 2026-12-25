"""QA grounding targets built only from the supplied history frames.

* Q4 ``target_kf``: most recent supplied history frame that shows a target of a stage.
* Q5 ``target_kf_direction``: bearing of that keyframe's camera position from the current pose.
* Q6 ``explored_area``: which nearby directions (left/right/back) supplied history already faced.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

from Compass.compass.data.keyframe_map import integrate_se2

DEFAULT_KF_HERE_RADIUS_M = 0.3
KF_BEARINGS = ("front", "front_left", "left", "back_left", "back", "back_right", "right", "front_right")
KF_DIRECTION_VALUES = (*KF_BEARINGS, "here", "none")
GROUNDING_QA_FIELDS = ("target_kf", "target_kf_direction")
MAX_HISTORY_IDS = 63

EXPLORED_AREA_VALUES = (
    "none", "left", "right", "back", "left;right", "left;back", "right;back", "left;right;back",
)
Q6_QUESTION = "Which nearby directions have been checked?"
EXPLORED_RADIUS_M = 1.0
EXPLORED_HALF_WIDTH_DEG = 45.0


def validate_here_radius(radius: float) -> float:
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("here radius must be finite and nonnegative")
    return radius


def stage_target_kf(
    stage_frames: Sequence[int] | None, history: Sequence[int], current: int
) -> tuple[bool, int | None]:
    """Return (eligible, local history ID or None).

    ``stage_frames`` are the source frames where the stage's target was detected. ``None``
    (no detection annotation) and ``[]`` (annotated, no hits) are both ineligible. An eligible
    stage whose detections are absent from the supplied history yields ``(True, None)``.
    """
    if len(history) > MAX_HISTORY_IDS or any(f >= current for f in history):
        raise ValueError(f"Q4 history must be at most {MAX_HISTORY_IDS} frames before current")
    if any(b <= a for a, b in itertools.pairwise(history)):
        raise ValueError("Q4 history must be strictly chronological")
    if not stage_frames:
        return False, None
    visible = set(stage_frames)
    hits = [i for i, frame in enumerate(history) if frame in visible]
    return True, hits[-1] if hits else None


def keyframe_direction(
    xy: np.ndarray, yaw: np.ndarray, history: Sequence[int], target_kf: int | None, current: int,
    here_radius_m: float = DEFAULT_KF_HERE_RADIUS_M,
) -> str:
    """Q5: 45-degree sector of the target keyframe's camera position in the current body frame."""
    radius = validate_here_radius(here_radius_m)
    if target_kf is None:
        return "none"
    frame = history[target_kf]
    if not 0 <= frame < current < len(xy):
        raise ValueError("keyframe direction requires a past frame and a valid current pose")
    dx, dy = xy[frame] - xy[current]
    c, s = math.cos(float(yaw[current])), math.sin(float(yaw[current]))
    dx, dy = c * dx + s * dy, -s * dx + c * dy
    if math.hypot(dx, dy) <= radius:
        return "here"
    return KF_BEARINGS[math.floor((math.atan2(dy, dx) + math.pi / 8) / (math.pi / 4)) % 8]


def explored_area(actions: np.ndarray, history: Sequence[int], current: int) -> str:
    """Q6: directions (left / right / back, ±45 deg) faced by history frames within 1 m of current."""
    if any(not 0 <= f < current for f in history):
        raise ValueError("Q6 history frames must precede current")
    if not history:
        return "none"
    xy, yaw = integrate_se2(np.asarray(actions, dtype=np.float64)[:current])
    checked = set()
    for frame in history:
        if math.hypot(*(xy[frame] - xy[current])) > EXPLORED_RADIUS_M:
            continue
        dyaw = (math.degrees(float(yaw[frame] - yaw[current])) + 180.0) % 360.0 - 180.0
        for direction, centre in (("left", 90.0), ("right", -90.0), ("back", 180.0)):
            if abs((dyaw - centre + 180.0) % 360.0 - 180.0) <= EXPLORED_HALF_WIDTH_DEG + 1e-10:
                checked.add(direction)
    return ";".join(d for d in ("left", "right", "back") if d in checked) or "none"
