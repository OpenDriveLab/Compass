"""Go2 execution policy. Body-frame distances are in metres; angles are in radians."""

import math

import numpy as np


def relative_pose(origin, odom):
    """Express measured camera poses in the first observation's coordinate frame."""
    transform = np.linalg.inv(origin) @ odom
    yaw = math.atan2(transform[1, 0], transform[0, 0])
    return [float(transform[0, 3]), float(transform[1, 3]), yaw]


def is_keyframe(pose, previous):
    if previous is None:
        return True
    distance = math.hypot(pose[0] - previous[0], pose[1] - previous[1])
    turn = (pose[2] - previous[2] + math.pi) % (2 * math.pi) - math.pi
    return distance >= 0.8 or abs(turn) >= math.radians(15)


def process_action(action):
    dx, dy, yaw = action
    dx = 0.0 if abs(dx) < 0.01 else dx
    dy = 0.0 if abs(dy) < 0.01 else dy
    yaw = 0.0 if abs(yaw) < math.radians(1) else yaw
    return [dx, dy, yaw]


def process_actions(actions):
    """Execute the first four predictions, optionally followed by a turn in place."""
    candidates = [process_action(a) for a in actions[:8]]
    if len(candidates) < 4:
        return candidates
    for a in candidates:
        a[0] = max(0.0, min(0.5, a[0]))
        angle = abs(math.degrees(a[2]))
        scale = 0.0 if angle > 5 else 0.05 if angle > 3 else 1.0
        a[0] *= scale
        a[1] *= scale

    first, second = candidates[:4], candidates[4:]
    turn = abs(sum(a[2] for a in second))
    if len(second) < 4 or turn <= abs(sum(a[2] for a in first)) or math.degrees(turn) <= 10:
        return first
    return [[0.7 * x, 0.7 * y, yaw] for x, y, yaw in first] + [[0.0, 0.0, a[2]] for a in second]
