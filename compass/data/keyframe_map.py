"""Numbered keyframe map: supplied history poses drawn in the current body frame.

The map is one extra reasoner image placed between history and current. It shows the
history camera poses (blue circles labelled with their local 0-based history IDs and
heading arrows), the current pose (red ``C`` and heading arrow), a grey temporal path and
metric axes. Positions are fit to the canvas with one uniform scale; the plot may rotate
90 degrees to use the long side, and the +x/+y axis arrows always show the orientation.
Nearby markers are merged so labels never overlap (``n~m`` ranges, comma lists).

Poses are integrated from the raw actions before normalization.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HISTORY_COLOR = (40, 90, 200)
CURRENT_COLOR = (220, 40, 40)
BACKGROUND = (255, 255, 255)
MARKER_MERGE_PX = 26.0
MARKER_RADIUS = 8.0


def integrate_se2(actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``actions[n, >=3]`` body-frame steps -> ``xy[n+1, 2]``, ``yaw[n+1]`` indexed by frame.

    Step ``i`` is rotated by the yaw *before* that step.
    """
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError(f"actions must be [n, >=3], got {a.shape}")
    yaw = np.cumsum(a[:, 2])
    yaw_before = np.concatenate([[0.0], yaw[:-1]])
    c, s = np.cos(yaw_before), np.sin(yaw_before)
    steps = np.stack([c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1]], 1)
    xy = np.concatenate([[[0.0, 0.0]], np.cumsum(steps, 0)])
    return xy, np.concatenate([[0.0], yaw])


def render_keyframe_map(
    actions: np.ndarray, history: Sequence[int], current: int, resolution: tuple[int, int]
) -> np.ndarray:
    """Map for source frames ``history`` (all ``< current``) plus ``current``; ``uint8 [H, W, 3]``."""
    if not 0 <= current < len(actions):
        raise ValueError(f"current={current} out of [0, {len(actions) - 1}]")
    if any(not 0 <= f < current for f in history):
        raise ValueError("map history frames must precede current")
    xy, yaw = integrate_se2(actions)
    frames = [*history, current]
    return render_keyframe_map_from_poses(np.column_stack([xy[frames], yaw[frames]]), resolution)


def render_keyframe_map_from_poses(poses: np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    """``poses[N, 3]`` = (x, y, yaw) in input order with current last; ``uint8 [H, W, 3]``."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("poses must be finite [N, 3] with current last")
    width, height = int(resolution[0]), int(resolution[1])

    # Current body frame: origin at current, rotated by -yaw.
    theta = float(poses[-1, 2])
    c, s = math.cos(-theta), math.sin(-theta)
    rel = poses[:, :2] - poses[-1, :2]
    body = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]], 1)

    # Left/bottom margins hold the metric axes.
    left, right = min(60.0, width * 0.22), width - min(20.0, width * 0.07)
    top, bottom = min(24.0, height * 0.13), height - min(42.0, height * 0.24)
    screen_cx, screen_cy = (left + right) / 2, (top + bottom) / 2
    lo_x, hi_x = float(body[:, 0].min()), float(body[:, 0].max())
    lo_y, hi_y = float(body[:, 1].min()), float(body[:, 1].max())
    span_x, span_y = hi_x - lo_x, hi_y - lo_y
    has_extent = span_x > 1e-6 or span_y > 1e-6
    if has_extent:
        upright = min((bottom - top) / max(span_x, 1e-6), (right - left) / max(span_y, 1e-6))
        sideways = min((right - left) / max(span_x, 1e-6), (bottom - top) / max(span_y, 1e-6))
        rotated = sideways > upright
        scale = sideways if rotated else upright
    else:
        rotated, scale = False, 1.0
    cx_m, cy_m = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2

    def to_screen(p):
        if rotated:  # screen right = +x, up = +y
            return (screen_cx + (p[0] - cx_m) * scale, screen_cy - (p[1] - cy_m) * scale)
        return (screen_cx - (p[1] - cy_m) * scale, screen_cy - (p[0] - cx_m) * scale)  # up = +x, left = +y

    img = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(img)
    _draw_axes(draw, (left, top, right, bottom), (cx_m, cy_m), (screen_cx, screen_cy), scale,
               has_extent, width, height, rotated)
    headings = [float(yaw) - theta - (math.pi / 2 if rotated else 0.0) for yaw in poses[:, 2]]
    _draw_markers(draw, [to_screen(p) for p in body], headings,
                  label_bounds=(max(1.0, left - 10), 1.0, width - 2.0, bottom + 10))
    return np.array(img, dtype=np.uint8)


def _font(name: str, size: int):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def _axis_ticks(center_value, center_pixel, scale, pixel_min, pixel_max, direction=-1.0):
    """Nice metre ticks ``(value_m, pixel)`` across a pixel range; at least two."""
    edges = [center_value + (p - center_pixel) / (direction * scale) for p in (pixel_min, pixel_max)]
    low, high = min(edges), max(edges)
    desired = (high - low) / 3
    magnitude = 10.0 ** math.floor(math.log10(desired))
    step = next(v * magnitude for v in (1.0, 2.0, 2.5, 5.0, 10.0) if v * magnitude >= desired)
    while True:
        first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
        ticks = [(k * step, center_pixel + direction * (k * step - center_value) * scale)
                 for k in range(first, last + 1)]
        if len(ticks) >= 2:
            return ticks
        step /= 2


def _draw_axes(draw, bounds, body_center, screen_center, scale, has_extent, width, height, rotated):
    left, top, right, bottom = bounds
    cx_m, cy_m = body_center
    screen_cx, screen_cy = screen_center
    font = _font("DejaVuSans.ttf", max(7, round(10 * min(width / 320, height / 192))))
    ink, grid = (65, 65, 65), (231, 234, 239)
    ax, ay = left - min(16.0, width * 0.05), bottom + min(17.0, height * 0.1)
    axis_scale = scale if has_extent else min(right - left, bottom - top) / 2

    def text(x, y, value, align):
        label = "0" if abs(value) < 1e-12 else f"{value:.4g}"
        box = draw.textbbox((0, 0), label, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        lx, ly = (x - tw, y - th / 2) if align == "right" else (x - tw / 2, y)
        draw.text((max(0, lx) - box[0], max(0, ly) - box[1]), label, font=font, fill=ink)

    def vertical_ticks(ticks):  # ticks along the vertical axis at x=ax
        for value, pixel in ticks:
            if has_extent:
                draw.line([(left, pixel), (right, pixel)], fill=grid, width=1)
            draw.line([(ax - 3, pixel), (ax + 3, pixel)], fill=ink, width=1)
            text(ax - 6, pixel, value, "right")

    def horizontal_ticks(ticks):  # ticks along the horizontal axis at y=ay
        for value, pixel in ticks:
            if has_extent:
                draw.line([(pixel, top), (pixel, bottom)], fill=grid, width=1)
            draw.line([(pixel, ay - 3), (pixel, ay + 3)], fill=ink, width=1)
            text(pixel, ay + 5, value, "center")

    if rotated:
        horizontal_ticks(_axis_ticks(cx_m, screen_cx, axis_scale, left, right, direction=1.0))
        vertical_ticks(_axis_ticks(cy_m, screen_cy, axis_scale, top, bottom))
        draw.line([(left, ay), (right, ay)], fill=ink, width=1)
        draw.polygon([(right + 4, ay), (right - 2, ay - 3), (right - 2, ay + 3)], fill=ink)
        draw.line([(ax, bottom), (ax, top)], fill=ink, width=1)
        draw.polygon([(ax, top - 4), (ax - 3, top + 2), (ax + 3, top + 2)], fill=ink)
        draw.text((right - 38, ay - 12), "+x (m)", font=font, fill=ink)
        draw.text((2, 2), "+y (m)", font=font, fill=ink)
    else:
        vertical_ticks(_axis_ticks(cx_m, screen_cy, axis_scale, top, bottom))
        horizontal_ticks(_axis_ticks(cy_m, screen_cx, axis_scale, left, right))
        draw.line([(ax, bottom), (ax, top)], fill=ink, width=1)
        draw.polygon([(ax, top - 4), (ax - 3, top + 2), (ax + 3, top + 2)], fill=ink)
        draw.line([(right, ay), (left, ay)], fill=ink, width=1)
        draw.polygon([(left - 4, ay), (left + 2, ay - 3), (left + 2, ay + 3)], fill=ink)
        draw.text((2, 2), "+x (m)", font=font, fill=ink)
        draw.text((2, ay - 5), "+y (m)", font=font, fill=ink)


def _id_ranges(ids):
    runs = []
    for i in ids:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return ",".join(str(a) if a == b else f"{a}~{b}" for a, b in runs)


def _cluster(points, min_separation):
    """Greedily merge the closest marker groups until no two centres are closer than ``min_separation``."""
    groups = [[i] for i in range(len(points))]

    def centre(group):
        return (sum(points[i][0] for i in group) / len(group), sum(points[i][1] for i in group) / len(group))

    while len(groups) > 1:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                distance = math.dist(centre(groups[i]), centre(groups[j]))
                if best is None or distance < best[0]:
                    best = (distance, i, j)
        if best[0] >= min_separation:
            break
        _, i, j = best
        groups[i] = sorted(groups[i] + groups[j])
        del groups[j]
    return groups


def _draw_heading(draw, x, y, angle, color, start, length, width):
    dx, dy = -math.sin(angle), -math.cos(angle)
    tip = (x + length * dx, y + length * dy)
    draw.line([(x + start * dx, y + start * dy), tip], fill=color, width=width)
    base = (tip[0] - 3 * dx, tip[1] - 3 * dy)
    draw.polygon([tip, (base[0] - 2 * dy, base[1] + 2 * dx), (base[0] + 2 * dy, base[1] - 2 * dx)], fill=color)


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _draw_markers(draw, points, headings, *, label_bounds):
    current = len(points) - 1
    radius = MARKER_RADIUS
    centres, markers = {}, []
    for group in _cluster(points, MARKER_MERGE_PX):
        x = sum(points[i][0] for i in group) / len(group)
        y = sum(points[i][1] for i in group) / len(group)
        centres.update({i: (x, y) for i in group})
        history = [i for i in group if i < current]
        angles = []  # history headings within 15 degrees share one arrow
        for i in history:
            a = headings[i]
            if not any(abs(math.atan2(math.sin(a - b), math.cos(a - b))) < math.radians(15) for b in angles):
                angles.append(a)
        markers.append((x, y, angles, _id_ranges(history), current in group))

    path = [centres[i] for i in range(len(points))]
    for i, (start, end) in enumerate(itertools.pairwise(path)):
        if math.dist(start, end) < 0.5:
            continue
        shade = int(175 - 125 * (i + 1) / max(1, len(path) - 1))
        draw.line([start, end], fill=(shade, shade, shade), width=2)

    font, small = _font("DejaVuSans-Bold.ttf", 8), _font("DejaVuSans-Bold.ttf", 7)
    left, top, right, bottom = label_bounds
    occupied = [(x - radius - 3, y - radius - 3, x + radius + 3, y + radius + 3) for x, y, *_ in markers]
    # Reserve every arrow before placing labels.
    for x, y, angles, _, has_current in markers:
        for a in [*angles, *([headings[-1]] if has_current else [])]:
            tip = (x - 17 * math.sin(a), y - 17 * math.cos(a))
            occupied.append((min(x, tip[0]) - 3, min(y, tip[1]) - 3, max(x, tip[0]) + 3, max(y, tip[1]) + 3))

    def wrap(text):
        lines = []
        for part in text.split(","):
            if not lines or len(lines[-1]) + len(part) + 1 > 14:
                lines.append(part)
            else:
                lines[-1] += "," + part
        return "\n".join(lines)

    def label(x, y, text):
        text = wrap(text)
        box = draw.multiline_textbbox((0, 0), text, font=small, spacing=0)
        tw, th = box[2] - box[0], box[3] - box[1]
        gap = radius + 5
        offsets = ((gap, -th / 2), (-gap - tw, -th / 2), (-tw / 2, gap), (-tw / 2, -gap - th),
                   (gap, gap), (-gap - tw, gap), (gap, -gap - th), (-gap - tw, -gap - th),
                   (gap + 10, -th / 2), (-gap - tw - 10, -th / 2), (-tw / 2, gap + 10), (-tw / 2, -gap - th - 10))
        candidates = []
        for rank, (ox, oy) in enumerate(offsets):
            lx, ly = x + ox, y + oy
            rect = (lx - 2, ly - 1, lx + tw + 2, ly + th + 1)
            if rect[0] < left or rect[1] < top or rect[2] > right or rect[3] > bottom:
                continue
            candidates.append((sum(_overlap(rect, o) for o in occupied), rank, lx, ly, rect))
        if not candidates:
            lx = max(left + 2, min(right - tw - 2, x + gap))
            ly = max(top + 1, min(bottom - th - 1, y - th / 2))
            rect = (lx - 2, ly - 1, lx + tw + 2, ly + th + 1)
            candidates = [(sum(_overlap(rect, o) for o in occupied), len(offsets), lx, ly, rect)]
        _, _, lx, ly, rect = min(candidates, key=lambda c: (c[0], c[1]))
        occupied.append(rect)
        draw.line([(x, y), (min(max(x, rect[0]), rect[2]), min(max(y, rect[1]), rect[3]))],
                  fill=(135, 160, 220), width=1)
        draw.rectangle(rect, fill=BACKGROUND, outline=(190, 195, 205), width=1)
        draw.multiline_text((lx - box[0], ly - box[1]), text, font=small, fill=HISTORY_COLOR, spacing=0)

    for x, y, _, ids, _ in markers:
        if ids:
            label(x, y, ids)
    box = (lambda x, y: (x - radius, y - radius, x + radius, y + radius))
    for x, y, angles, _, has_current in markers:
        if angles:
            draw.ellipse(box(x, y), fill=BACKGROUND, outline=HISTORY_COLOR, width=2)
        if has_current:
            if angles:
                draw.arc(box(x, y), -90, 90, fill=CURRENT_COLOR, width=3)
            else:
                draw.ellipse(box(x, y), fill=BACKGROUND, outline=CURRENT_COLOR, width=3)
        for a in angles:
            _draw_heading(draw, x, y, a, HISTORY_COLOR, start=radius, length=15, width=2)
        if has_current:
            tb = draw.textbbox((0, 0), "C", font=font)
            draw.text((x - (tb[2] - tb[0]) / 2 - tb[0], y - (tb[3] - tb[1]) / 2 - tb[1]), "C", font=font,
                      fill=CURRENT_COLOR)
            _draw_heading(draw, x, y, headings[-1], CURRENT_COLOR, start=radius, length=17, width=3)
