"""
detector.py
Orbital Guardian — Detecção de Objetos em Movimento
Usa subtração de fundo (MOG2) + análise de contornos como frontend
do pipeline de visão computacional. Extrai bounding boxes que alimentam
o MultiObjectTracker.
"""

import cv2
import numpy as np


class MotionDetector:
    """
    Detector de objetos em movimento baseado em Background Subtraction (MOG2).

    Pipeline:
    1. Subtrai background adaptativo com MOG2
    2. Aplica filtros morfológicos para remover ruído
    3. Extrai contornos e filtra por área
    4. Retorna bboxes prontas para o tracker
    """

    def __init__(
        self,
        min_area: int = 500,
        max_area: int = 80_000,
        history: int = 300,
        var_threshold: float = 16.0,
        detect_shadows: bool = False,
    ):
        self.min_area = min_area
        self.max_area = max_area

        # MOG2 — modelo de mistura de gaussianas para background
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )

        # Kernels morfológicos
        self._kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Máscara de ROI (opcional — definida externamente)
        self.roi_mask: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> tuple[list[tuple], np.ndarray]:
        """
        Processa frame e retorna bboxes dos objetos detectados.

        Returns:
            (bboxes, fg_mask)
            bboxes: lista de (x1, y1, x2, y2)
            fg_mask: máscara de foreground em escala de cinza
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Subtração de fundo
        fg_mask = self.bg_subtractor.apply(blurred)

        # Remove ruído: opening remove pixels isolados,
        # closing fecha buracos dentro dos objetos
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  self._kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._kernel_close)
        fg_mask = cv2.dilate(fg_mask, self._kernel_dilate, iterations=2)

        if self.roi_mask is not None:
            fg_mask = cv2.bitwise_and(fg_mask, self.roi_mask)

        _, binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        bboxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area <= area <= self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append((x, y, x + w, y + h))

        return bboxes, fg_mask

    def set_roi(self, frame_shape: tuple, roi: tuple | None) -> None:
        """
        Define máscara de Region of Interest.
        roi: (x1, y1, x2, y2) ou None para frame completo.
        """
        if roi is None:
            self.roi_mask = None
            return
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = roi
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        self.roi_mask = mask
