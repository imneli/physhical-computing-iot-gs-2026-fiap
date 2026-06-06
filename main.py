"""
main.py
Orbital Guardian - Vision Engine
Entry point principal: captura webcam/vídeo em tempo real,
executa pipeline completo e exibe HUD de risco de colisão.

Uso:
    python main.py                    # webcam padrão
    python main.py --source 1         # segunda webcam
    python main.py --source video.mp4 # arquivo de vídeo
    python main.py --demo             # modo demo com objetos sintéticos
    python main.py --pose             # ativa detecção de pose (MediaPipe)
    python main.py --save out.avi     # grava saída em vídeo

Teclas durante execução:
    Q / ESC  - sair
    P        - toggle pose detection
    D        - toggle máscara de debug (foreground mask)
    R        - reset tracker
    S        - screenshot (salva frame atual)
    SPACE    - pause/resume
"""

import sys
import os
import argparse
import time
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Garante que src/ esteja no path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from detector import MotionDetector
from tracker import MultiObjectTracker
from conjunction import analyze_conjunctions, RISK_COLORS
from visualizer import (
    draw_track,
    draw_conjunction_arc,
    draw_hud_panel,
    draw_pose_landmarks,
)

# ─── Modo Demo - gerador de objetos sintéticos ──────────────────────────────

class SyntheticScene:
    """
    Gera cena sintética com objetos se movendo em trajetórias parametrizadas.
    Garante que a demo funciona sem webcam e demonstra conjunções de forma
    didática.
    """

    def __init__(self, width: int = 960, height: int = 540):
        self.w = width
        self.h = height
        self.t = 0

        self._objects = [
            {"type": "linear", "start": (50, 270),  "vel": (4, 0),  "size": (60, 40)},
            {"type": "linear", "start": (910, 270), "vel": (-4, 0), "size": (60, 40)},
            {"type": "linear", "start": (480, 30),  "vel": (0, 3),  "size": (50, 35)},
            {"type": "linear", "start": (100, 100), "vel": (2, 2),  "size": (45, 45)},
            {"type": "sine",   "cx": 480, "cy": 400, "ax": 200, "ay": 60,
             "fx": 0.015, "fy": 0.03, "px": 0, "py": 1.57, "size": (50, 35)},
        ]

        self._positions = [
            np.array(o["start"], dtype=float) if o["type"] == "linear"
            else np.array([o["cx"], o["cy"]], dtype=float)
            for o in self._objects
        ]
        self._bg = self._make_background()

    def _make_background(self) -> np.ndarray:
        bg = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        bg[:] = (8, 10, 18)

        for x in range(0, self.w, 60):
            cv2.line(bg, (x, 0), (x, self.h), (16, 22, 38), 1)
        for y in range(0, self.h, 60):
            cv2.line(bg, (0, y), (self.w, y), (16, 22, 38), 1)

        rng = np.random.default_rng(42)
        for _ in range(180):
            sx = int(rng.integers(0, self.w))
            sy = int(rng.integers(0, self.h))
            b = int(rng.integers(30, 160))
            bg[sy, sx] = (b, b, min(255, b + 25))
        for _ in range(25):
            sx = int(rng.integers(0, self.w))
            sy = int(rng.integers(0, self.h))
            b = int(rng.integers(140, 230))
            cv2.circle(bg, (sx, sy), 1, (b, b, min(255, b + 45)), -1, cv2.LINE_AA)

        cx, cy = self.w // 2, self.h // 2
        for r in [100, 190, 300, 420]:
            cv2.circle(bg, (cx, cy), r, (20, 30, 52), 1, cv2.LINE_AA)
        cv2.line(bg, (cx - 18, cy), (cx + 18, cy), (22, 35, 55), 1)
        cv2.line(bg, (cx, cy - 18), (cx, cy + 18), (22, 35, 55), 1)

        return bg

    def get_frame_and_bboxes(self) -> tuple[np.ndarray, list[tuple]]:
        self.t += 1
        frame = self._bg.copy()

        rng = np.random.default_rng(self.t % 400)
        for _ in range(10):
            sx = int(rng.integers(0, self.w))
            sy = int(rng.integers(0, self.h))
            b = int(rng.integers(80, 200))
            frame[sy, sx] = (b, b, min(255, b + 35))

        bboxes = []
        for i, obj in enumerate(self._objects):
            if obj["type"] == "linear":
                self._positions[i] += np.array(obj["vel"], dtype=float)
                for dim in range(2):
                    limit = self.w if dim == 0 else self.h
                    if self._positions[i][dim] < 0 or self._positions[i][dim] > limit:
                        self._objects[i]["vel"] = (
                            -obj["vel"][0] if dim == 0 else obj["vel"][0],
                            -obj["vel"][1] if dim == 1 else obj["vel"][1],
                        )
            else:
                self._positions[i][0] = (
                    obj["cx"] + obj["ax"] * np.sin(obj["fx"] * self.t + obj["px"])
                )
                self._positions[i][1] = (
                    obj["cy"] + obj["ay"] * np.sin(obj["fy"] * self.t + obj["py"])
                )

            cx, cy = int(self._positions[i][0]), int(self._positions[i][1])
            sw, sh = obj["size"]
            x1 = max(0, cx - sw // 2)
            y1 = max(0, cy - sh // 2)
            x2 = min(self.w - 1, cx + sw // 2)
            y2 = min(self.h - 1, cy + sh // 2)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (75, 105, 150), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 195, 240), 1)
            if (x2 - x1) > 8:
                highlight_w = (x2 - x1) // 3
                cv2.rectangle(frame, (x1 + 2, y1 + 2), (x1 + highlight_w, y2 - 2),
                              (110, 145, 190), -1)

            panel_h = max(4, sh // 4)
            panel_w_wing = sw // 2
            wy1, wy2 = cy - panel_h // 2, cy + panel_h // 2
            if 0 <= wy1 and wy2 < self.h:
                lx = max(0, x1 - panel_w_wing)
                rx = min(self.w - 1, x2 + panel_w_wing)
                cv2.rectangle(frame, (lx, wy1), (x1, wy2), (45, 75, 115), -1)
                cv2.rectangle(frame, (lx, wy1), (x1, wy2), (80, 125, 175), 1)
                cv2.rectangle(frame, (x2, wy1), (rx, wy2), (45, 75, 115), -1)
                cv2.rectangle(frame, (x2, wy1), (rx, wy2), (80, 125, 175), 1)

            cv2.circle(frame, (cx, cy), 2, (220, 240, 255), -1, cv2.LINE_AA)
            bboxes.append((x1, y1, x2, y2))

        return frame, bboxes


def run(args: argparse.Namespace) -> None:
    """Loop principal de captura, processamento e visualização."""

    # ── Inicialização de fontes ──
    use_demo = args.demo
    use_pose = args.pose
    show_debug = False
    paused = False
    frame_count = 0

    if not use_demo:
        source = int(args.source) if args.source.isdigit() else args.source
        # On Windows, CAP_DSHOW is more reliable than the default MSMF backend
        backend = cv2.CAP_DSHOW if (isinstance(source, int) and sys.platform == "win32") else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            print(f"[ERRO] Não foi possível abrir fonte: {source}")
            print("       Use --demo para modo de demonstração sem câmera.")
            sys.exit(1)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[OK] Captura iniciada: {W}x{H}")
    else:
        W, H = 1280, 720
        synthetic = SyntheticScene(W, H)
        print(f"[OK] Modo demo ativado: {W}x{H}")

    detector = MotionDetector(min_area=400 if use_demo else 500)
    tracker  = MultiObjectTracker(max_distance=100, max_misses=15, min_hits=2)

    pose_module = None
    mp_pose_obj = None
    mp_drawing = None
    mp_drawing_styles = None
    if use_pose:
        try:
            import mediapipe as mp
            mp_pose_obj = mp.solutions.pose
            mp_drawing = mp.solutions.drawing_utils
            mp_drawing_styles = mp.solutions.drawing_styles
            pose_module = mp_pose_obj.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            print("[OK] MediaPipe Pose ativado")
        except ImportError:
            print("[AVISO] MediaPipe não instalado. Pose desativado.")
            use_pose = False

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(args.save, fourcc, 20.0, (W, H))
        print(f"[OK] Gravando saída em: {args.save}")

    fps_history = []
    t_last = time.perf_counter()

    print("\n[ORBITAL GUARDIAN] Pipeline iniciado.")
    print("Teclas: Q/ESC=sair  P=pose  D=debug  R=reset  S=screenshot  SPACE=pause\n")

    WIN_NAME = "Orbital Guardian - Vision Engine"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, int(W * 1.3), int(H * 1.3))

    # Principal Loop
    while True:
        t_now = time.perf_counter()

        if not paused:
            # 1. Captura
            if use_demo:
                frame_raw, demo_bboxes = synthetic.get_frame_and_bboxes()
            else:
                ret, frame_raw = cap.read()
                if not ret:
                    print("[INFO] Fim do vídeo.")
                    break
                demo_bboxes = None

            frame_count += 1

            # 2. Detecção de objetos em movimento
            if use_demo and demo_bboxes is not None:
                bboxes = demo_bboxes
                fg_mask = np.zeros((H, W), dtype=np.uint8)
            else:
                bboxes, fg_mask = detector.detect(frame_raw)

            # 3. Rastreamento multi-objeto
            confirmed_tracks = tracker.update(bboxes)

            # Build lookup dict para o visualizer
            tracks_by_id = {t.track_id: t for t in confirmed_tracks}

            # 4. Análise de conjunções
            events = analyze_conjunctions(confirmed_tracks, horizon_frames=30)

            # 5. Pose MediaPipe (se ativo)
            pose_result = None
            if use_pose and pose_module is not None:
                rgb = cv2.cvtColor(frame_raw, cv2.COLOR_BGR2RGB)
                pose_result = pose_module.process(rgb)

            # 6. Renderização
            output = frame_raw.copy()

            # a) Arcos de conjunção (abaixo dos tracks)
            for ev in events:
                draw_conjunction_arc(output, ev, tracks_by_id)

            # b) Tracks individuais
            for trk in confirmed_tracks:
                draw_track(output, trk)

            # c) Pose landmarks
            if pose_result is not None:
                draw_pose_landmarks(
                    output, pose_result,
                    mp_pose_obj, mp_drawing, mp_drawing_styles
                )

            # d) Painel HUD
            fps_history.append(1.0 / max(t_now - t_last, 1e-6))
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps_smooth = sum(fps_history) / len(fps_history)

            draw_hud_panel(output, confirmed_tracks, events, fps_smooth, frame_count)

            # e) Painel de debug (foreground mask)
            if show_debug and not use_demo:
                debug_h = H // 4
                debug_w = W // 4
                fg_small = cv2.resize(fg_mask, (debug_w, debug_h))
                fg_color = cv2.cvtColor(fg_small, cv2.COLOR_GRAY2BGR)
                cv2.putText(fg_color, "FG MASK", (5, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
                output[H - debug_h:H, 0:debug_w] = fg_color

            # f) Mode tag (bottom-left pill)
            mode_tag = "DEMO MODE" if use_demo else "LIVE"
            pose_tag = " | POSE ON" if (use_pose and pose_result) else ""
            full_tag = f"  {mode_tag}{pose_tag}  "
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(full_tag, font, 0.40, 1)
            tx, ty = 8, H - 10
            ov = output.copy()
            cv2.rectangle(ov, (tx - 2, ty - th - 4), (tx + tw + 2, ty + 4),
                          (10, 12, 22), -1)
            cv2.addWeighted(ov, 0.78, output, 0.22, 0, output)
            cv2.rectangle(output, (tx - 2, ty - th - 4), (tx + tw + 2, ty + 4),
                          (30, 50, 80), 1)
            cv2.putText(output, full_tag, (tx, ty), font, 0.40, (80, 110, 150), 1, cv2.LINE_AA)

        else:
            # Frozen frame with pause overlay
            font = cv2.FONT_HERSHEY_SIMPLEX
            pause_text = "[ PAUSED ]"
            (tw, th), _ = cv2.getTextSize(pause_text, font, 0.9, 2)
            px, py = W // 2 - tw // 2, H // 2
            ov = output.copy()
            cv2.rectangle(ov, (px - 14, py - th - 10), (px + tw + 14, py + 10),
                          (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.65, output, 0.35, 0, output)
            cv2.rectangle(output, (px - 14, py - th - 10), (px + tw + 14, py + 10),
                          (0, 200, 255), 1)
            cv2.putText(output, pause_text, (px, py), font, 0.9, (0, 200, 255), 2, cv2.LINE_AA)

        # 7. Exibição
        cv2.imshow(WIN_NAME, output)

        # 8. Grava se necessário
        if writer is not None and not paused:
            writer.write(output)

        t_last = t_now

        # 9. Teclado
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):   # Q ou ESC
            break
        elif key == ord('p') and not args.demo:
            use_pose = not use_pose
            print(f"[TOGGLE] Pose: {'ON' if use_pose else 'OFF'}")
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"[TOGGLE] Debug mask: {'ON' if show_debug else 'OFF'}")
        elif key == ord('r'):
            tracker = MultiObjectTracker(max_distance=100, max_misses=15, min_hits=2)
            print("[RESET] Tracker resetado")
        elif key == ord('s'):
            shot_path = f"screenshot_{frame_count:05d}.png"
            cv2.imwrite(shot_path, output)
            print(f"[SAVE] Screenshot: {shot_path}")
        elif key == ord(' '):
            paused = not paused
            print(f"[TOGGLE] {'Pausado' if paused else 'Retomado'}")

    # final
    if not use_demo:
        cap.release()
    if writer is not None:
        writer.release()
    if pose_module is not None:
        pose_module.close()
    cv2.destroyAllWindows()
    print("[ORBITAL GUARDIAN] Pipeline encerrado.")


# CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orbital Guardian - Vision Engine (Global Solution FIAP 2026)"
    )
    parser.add_argument(
        "--source", default="0",
        help="Fonte de vídeo: '0' para webcam, '1' para segunda cam, ou caminho para arquivo"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Modo de demonstração com objetos sintéticos (sem câmera)"
    )
    parser.add_argument(
        "--pose", action="store_true",
        help="Ativa detecção de pose corporal com MediaPipe (requer câmera)"
    )
    parser.add_argument(
        "--save", default=None, metavar="OUTPUT.AVI",
        help="Caminho para gravar o vídeo de saída"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
