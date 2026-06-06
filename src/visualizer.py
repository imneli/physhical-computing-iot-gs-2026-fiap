"""
visualizer.py
Orbital Guardian - Vision Engine
Renders the collision risk HUD over the video frame:
tracks, uncertainty ellipses, CPA arcs, conjunction panel.
"""

import cv2
import numpy as np
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracker import TrackState
    from conjunction import ConjunctionEvent

from conjunction import RISK_COLORS, RISK_THRESHOLDS


# --- Color palette ----------------------------------------------------------
COLOR_BG_PANEL   = (10,  12,  20)
COLOR_GRID       = (20,  30,  50)
COLOR_TEXT_MAIN  = (200, 230, 255)
COLOR_TEXT_DIM   = (80,  110, 150)
COLOR_ACCENT     = (0,   200, 255)
COLOR_TRACK      = (0,   180, 255)
COLOR_PREDICTION = (0,   255, 150)
COLOR_WARNING    = (0,   160, 255)

TRACK_PALETTE = [
    (0,  200, 255), (0,  255, 150), (200,   0, 255),
    (255, 150,   0), (0,  255, 255), (150, 255,   0),
    (255,  50, 100), (50,  100, 255),
]


def track_color(track_id: int) -> tuple[int, int, int]:
    return TRACK_PALETTE[(track_id - 1) % len(TRACK_PALETTE)]


# --- Drawing primitives -----------------------------------------------------

def _draw_corner_box(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    color: tuple,
    corner_len: int = 12,
    thickness: int = 2,
) -> None:
    """L-shaped corner markers for target-lock style bounding box."""
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness, cv2.LINE_AA)


def _status_dot(
    frame: np.ndarray, x: int, y: int, color: tuple, radius: int = 4
) -> None:
    cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)
    bright = tuple(min(255, c + 80) for c in color)
    cv2.circle(frame, (x, y), radius, bright, 1, cv2.LINE_AA)


def draw_dashed_line(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple,
    thickness: int = 1,
    dash_len: int = 8,
    gap_len: int = 5,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1:
        return
    ux, uy = dx / dist, dy / dist
    seg = dash_len + gap_len
    for i in range(int(dist / seg) + 1):
        s = i * seg
        e = min(s + dash_len, dist)
        p1 = (int(x1 + ux * s), int(y1 + uy * s))
        p2 = (int(x1 + ux * e), int(y1 + uy * e))
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


def draw_text_with_bg(
    frame: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_scale: float = 0.45,
    color: tuple = COLOR_TEXT_MAIN,
    bg_color: tuple = (10, 12, 20),
    thickness: int = 1,
    alpha: float = 0.7,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    overlay = frame.copy()
    pad = 3
    cv2.rectangle(
        overlay,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        bg_color, -1
    )
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def draw_track(frame: np.ndarray, trk: "TrackState") -> None:
    """Draws target box, trail, uncertainty ellipse, and velocity vector."""
    color = track_color(trk.track_id)
    risk_level = (
        "CRITICAL" if trk.risk_score > 0.5 else
        "HIGH"     if trk.risk_score > 0.1 else
        "MEDIUM"   if trk.risk_score > 0.01 else "LOW"
    )
    risk_color = RISK_COLORS.get(risk_level, color)

    cx, cy = int(trk.centroid[0]), int(trk.centroid[1])
    x1, y1, x2, y2 = [int(v) for v in trk.bbox]

    dim = tuple(c // 5 for c in color)
    cv2.rectangle(frame, (x1, y1), (x2, y2), dim, 1, cv2.LINE_AA)
    _draw_corner_box(frame, x1, y1, x2, y2, color, corner_len=12, thickness=2)

    if risk_level == "CRITICAL":
        pad = 5
        cv2.rectangle(frame, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad),
                      risk_color, 1, cv2.LINE_AA)

    trail = list(trk.trail)
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        c = tuple(int(v * alpha) for v in color)
        cv2.line(frame, trail[i - 1], trail[i], c, 1, cv2.LINE_AA)

    radius = max(5, int(trk.uncertainty))
    cv2.ellipse(frame, (cx, cy), (radius, max(3, radius // 3)),
                0, 0, 360, risk_color, 1, cv2.LINE_AA)

    speed = float(np.linalg.norm(trk.velocity))
    if speed > 0.5:
        ex = int(cx + trk.velocity[0] * 5.0)
        ey = int(cy + trk.velocity[1] * 5.0)
        cv2.arrowedLine(frame, (cx, cy), (ex, ey),
                        COLOR_PREDICTION, 1, cv2.LINE_AA, tipLength=0.3)

    draw_text_with_bg(frame, f"OBJ-{trk.track_id:02d}", (x1, y1 - 6), 0.42, color)
    draw_text_with_bg(frame, f"{speed:.1f}px/f", (x1, y1 - 20), 0.35, COLOR_TEXT_DIM)


def draw_conjunction_arc(
    frame: np.ndarray,
    event: "ConjunctionEvent",
    tracks: dict[int, "TrackState"],
) -> None:
    trk_a = tracks.get(event.id_a)
    trk_b = tracks.get(event.id_b)
    if trk_a is None or trk_b is None:
        return

    ca = (int(trk_a.centroid[0]), int(trk_a.centroid[1]))
    cb = (int(trk_b.centroid[0]), int(trk_b.centroid[1]))
    risk_color = RISK_COLORS[event.risk_level]

    if event.risk_level in ("CRITICAL", "HIGH"):
        cv2.line(frame, ca, cb, risk_color, 2, cv2.LINE_AA)
    else:
        draw_dashed_line(frame, ca, cb, risk_color, 1)

    mid_x = (ca[0] + cb[0]) // 2
    mid_y = (ca[1] + cb[1]) // 2
    cv2.circle(frame, (mid_x, mid_y), 5, risk_color, -1, cv2.LINE_AA)
    cv2.circle(frame, (mid_x, mid_y), 5, COLOR_TEXT_MAIN, 1, cv2.LINE_AA)
    label = f"{event.miss_distance:.0f}px | {event.risk_level}"
    draw_text_with_bg(frame, label, (mid_x + 8, mid_y + 4), 0.38, risk_color)


def draw_hud_panel(
    frame: np.ndarray,
    tracks: list["TrackState"],
    events: list["ConjunctionEvent"],
    fps: float,
    frame_count: int,
) -> None:
    h, w = frame.shape[:2]
    panel_w = 285
    panel_x = w - panel_w

    has_critical = any(e.risk_level == "CRITICAL" for e in events)

    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, 0), (w, h), COLOR_BG_PANEL, -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)

    cv2.line(frame, (panel_x, 0), (panel_x, h), COLOR_ACCENT, 1)

    hdr_bg = (0, 35, 58) if not has_critical else (45, 5, 12)
    cv2.rectangle(frame, (panel_x, 0), (w, 40), hdr_bg, -1)
    cv2.line(frame, (panel_x, 40), (w, 40), COLOR_ACCENT, 1)

    y = 18
    lh = 17

    def write(text, color=COLOR_TEXT_MAIN, scale=0.42, bold=False, indent=10):
        nonlocal y
        cv2.putText(frame, text, (panel_x + indent, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if bold else 1, cv2.LINE_AA)
        y += lh

    def dot_line(dot_color, text, text_color=COLOR_TEXT_MAIN, scale=0.40, indent=10):
        nonlocal y
        _status_dot(frame, panel_x + indent + 4, y - 4, dot_color, radius=3)
        cv2.putText(frame, text, (panel_x + indent + 14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 1, cv2.LINE_AA)
        y += lh

    def sep(color=COLOR_GRID):
        nonlocal y
        y += 3
        cv2.line(frame, (panel_x + 4, y), (w - 4, y), color, 1)
        y += 6

    write("ORBITAL GUARDIAN", COLOR_ACCENT, 0.50, bold=True)
    write("Vision Engine v1.0", COLOR_TEXT_DIM, 0.33)

    y = 50
    sep()

    write("SYSTEM STATUS", COLOR_TEXT_DIM, 0.37)

    obj_color = COLOR_ACCENT if tracks else COLOR_TEXT_DIM
    dot_line(obj_color, f"Tracked:      {len(tracks)}")

    ev_color = (
        RISK_COLORS["CRITICAL"] if has_critical else
        RISK_COLORS["HIGH"] if any(e.risk_level == "HIGH" for e in events) else
        COLOR_ACCENT if events else COLOR_TEXT_DIM
    )
    dot_line(ev_color, f"Conjunctions: {len(events)}")

    fps_color = (
        (0, 220, 100) if fps >= 25 else
        (0, 200, 255) if fps >= 15 else
        (0, 80, 220)
    )
    dot_line(fps_color, f"FPS:          {fps:.1f}")
    write(f"  Frame: {frame_count:05d}", COLOR_TEXT_DIM, 0.35)

    sep()

    write("ACTIVE ALERTS", COLOR_TEXT_DIM, 0.37)
    top = [e for e in events if e.risk_level in ("CRITICAL", "HIGH", "MEDIUM")][:5]
    if not top:
        write("  No active alerts", COLOR_TEXT_DIM, 0.37)
    else:
        for ev in top:
            c = RISK_COLORS[ev.risk_level]
            dot_line(c, f"OBJ-{ev.id_a:02d} x OBJ-{ev.id_b:02d}  [{ev.risk_level[:3]}]", c, 0.37)
            write(
                f"  CPA={ev.cpa_distance:.0f}px  Pc={ev.risk_score:.2e}",
                COLOR_TEXT_DIM, 0.33
            )

    sep()

    write("RISK LEVELS", COLOR_TEXT_DIM, 0.37)
    for level, threshold in [
        ("CRITICAL", RISK_THRESHOLDS["CRITICAL"]),
        ("HIGH",     RISK_THRESHOLDS["HIGH"]),
        ("MEDIUM",   RISK_THRESHOLDS["MEDIUM"]),
        ("LOW",      RISK_THRESHOLDS["LOW"]),
    ]:
        dot_line(RISK_COLORS[level], f"{level:<8} < {threshold}px", RISK_COLORS[level], 0.37)

    sep()

    write("SPACE -> EARTH SPINOFF", COLOR_TEXT_DIM, 0.35)
    write("  TLE   -> CV bbox",       COLOR_TEXT_DIM, 0.32)
    write("  SGP4  -> Kalman pred.",   COLOR_TEXT_DIM, 0.32)
    write("  Pc    -> risk_score",     COLOR_TEXT_DIM, 0.32)
    write("  CDM   -> this panel",     COLOR_TEXT_DIM, 0.32)

    if has_critical:
        alert_y = h - 30
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (panel_x + 4, alert_y - 14), (w - 4, alert_y + 6),
                      (60, 0, 0), -1)
        cv2.addWeighted(overlay2, 0.80, frame, 0.20, 0, frame)
        cv2.rectangle(frame, (panel_x + 4, alert_y - 14), (w - 4, alert_y + 6),
                      RISK_COLORS["CRITICAL"], 1)
        cv2.putText(frame, "!! COLLISION RISK !!",
                    (panel_x + 10, alert_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, RISK_COLORS["CRITICAL"], 2, cv2.LINE_AA)


def draw_pose_landmarks(
    frame: np.ndarray,
    pose_result,
    mp_pose,
    mp_drawing,
    mp_drawing_styles,
) -> None:
    if pose_result.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            pose_result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
        )
