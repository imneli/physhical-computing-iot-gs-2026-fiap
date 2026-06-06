"""
tracker.py
Orbital Guardian — Camada 1: Ingestão e Estado
Módulo de rastreamento multi-objeto com estimativa de incerteza posicional.
Implementa Sort-like tracking usando centroide + Kalman simplificado.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from collections import deque


@dataclass
class TrackState:
    """Estado de um objeto rastreado."""
    track_id: int
    centroid: np.ndarray          # (x, y)
    velocity: np.ndarray          # (vx, vy) px/frame
    uncertainty: float            # raio de incerteza estimado (px)
    bbox: tuple                   # (x1, y1, x2, y2)
    age: int = 0                  # frames desde criação
    hits: int = 1                 # frames com detecção confirmada
    misses: int = 0               # frames consecutivos sem detecção
    trail: deque = field(default_factory=lambda: deque(maxlen=30))
    risk_score: float = 0.0       # score de risco de conjunção (0–1)


class KalmanTracker:
    """
    Filtro de Kalman 4D simplificado: estado [x, y, vx, vy].
    Modela movimento com velocidade constante e incerteza crescente.
    """

    def __init__(self, initial_centroid: np.ndarray):
        self.kf = cv2.KalmanFilter(4, 2)

        # Matriz de transição: x' = x + vx, y' = y + vy
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Matriz de observação: medimos apenas x, y
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2

        # Ruído de medição — confiança no detector
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1

        # Covariância inicial
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        # Estado inicial
        self.kf.statePost = np.array(
            [initial_centroid[0], initial_centroid[1], 0, 0],
            dtype=np.float32
        ).reshape(4, 1)

    def predict(self) -> np.ndarray:
        """Propaga estado para o próximo frame."""
        return self.kf.predict()[:2].flatten()

    def update(self, centroid: np.ndarray) -> np.ndarray:
        """Incorpora nova medição e retorna estado corrigido."""
        measurement = np.array(centroid, dtype=np.float32).reshape(2, 1)
        corrected = self.kf.correct(measurement)
        return corrected[:2].flatten()

    @property
    def uncertainty_radius(self) -> float:
        """
        Raio de incerteza posicional derivado da covariância do filtro.
        Análogo à 'position uncertainty' dos TLEs orbitais.
        """
        cov = self.kf.errorCovPost[:2, :2]
        # Traço da covariância como proxy do volume de incerteza
        return float(np.sqrt(np.trace(cov))) * 10.0


class MultiObjectTracker:
    """
    Rastreador multi-objeto baseado em centroide + Kalman.
    Implementa a Camada 1 da engine Orbital Guardian:
    recebe detecções frame a frame, mantém identidade dos objetos
    e estima incerteza posicional — o mesmo papel do TLE + state vector
    no domínio orbital.
    """

    def __init__(
        self,
        max_distance: float = 80.0,
        max_misses: int = 10,
        min_hits: int = 2,
    ):
        self.max_distance = max_distance  
        self.max_misses = max_misses      
        self.min_hits = min_hits         

        self._next_id = 1
        self._kalman: dict[int, KalmanTracker] = {}
        self._tracks: dict[int, TrackState] = {}

    def update(self, detections: list[tuple]) -> list[TrackState]:
        """
        Atualiza o estado dos tracks com novas detecções.

        Args:
            detections: lista de (x1, y1, x2, y2) das bboxes detectadas

        Returns:
            Lista de TrackState confirmados (hits >= min_hits)
        """
        centroids = [self._bbox_to_centroid(d) for d in detections]

        # 1. Predição — propaga cada Kalman para t+1
        predicted = {
            tid: kf.predict()
            for tid, kf in self._kalman.items()
        }

        # 2. Associação — Hungarian simplificado por distância mínima
        matched, unmatched_trk, unmatched_det = self._associate(
            predicted, centroids
        )

        # 3. Atualização dos tracks associados
        for tid, det_idx in matched:
            centroid = centroids[det_idx]
            corrected = self._kalman[tid].update(centroid)
            trk = self._tracks[tid]
            old_centroid = trk.centroid.copy()
            trk.centroid = corrected
            trk.velocity = corrected - old_centroid
            trk.uncertainty = self._kalman[tid].uncertainty_radius
            trk.bbox = detections[det_idx]
            trk.hits += 1
            trk.misses = 0
            trk.age += 1
            trk.trail.append(tuple(corrected.astype(int)))

        # 4. Tracks sem match — incrementa miss, prediz posição
        for tid in unmatched_trk:
            trk = self._tracks[tid]
            if tid in predicted:
                trk.centroid = predicted[tid]
            trk.misses += 1
            trk.age += 1
            trk.uncertainty = self._kalman[tid].uncertainty_radius

        # 5. Novas detecções sem track — cria novos
        for det_idx in unmatched_det:
            self._create_track(centroids[det_idx], detections[det_idx])

        # 6. Remove tracks mortos
        dead = [tid for tid, trk in self._tracks.items()
                if trk.misses > self.max_misses]
        for tid in dead:
            del self._tracks[tid]
            del self._kalman[tid]

        # 7. Retorna apenas tracks confirmados
        confirmed = [
            trk for trk in self._tracks.values()
            if trk.hits >= self.min_hits
        ]
        return confirmed
                                             
    # helpers
    @staticmethod
    def _bbox_to_centroid(bbox: tuple) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)

    def _associate(
        self,
        predicted: dict[int, np.ndarray],
        centroids: list[np.ndarray],
    ) -> tuple[list, list, list]:
        """
        Associação gulosa por distância euclidiana mínima.
        (Greedy Hungarian aproximado — suficiente para poucos objetos)
        """
        if not predicted or not centroids:
            return [], list(predicted.keys()), list(range(len(centroids)))

        track_ids = list(predicted.keys())
        cost = np.zeros((len(track_ids), len(centroids)))
        for i, tid in enumerate(track_ids):
            for j, c in enumerate(centroids):
                cost[i, j] = np.linalg.norm(predicted[tid] - c)

        matched, unmatched_trk, unmatched_det = [], [], []
        used_det = set()

        for i, tid in enumerate(track_ids):
            best_j = int(np.argmin(cost[i]))
            if cost[i, best_j] < self.max_distance and best_j not in used_det:
                matched.append((tid, best_j))
                used_det.add(best_j)
            else:
                unmatched_trk.append(tid)

        unmatched_det = [j for j in range(len(centroids)) if j not in used_det]
        return matched, unmatched_trk, unmatched_det

    def _create_track(self, centroid: np.ndarray, bbox: tuple) -> None:
        tid = self._next_id
        self._next_id += 1
        self._kalman[tid] = KalmanTracker(centroid)
        self._tracks[tid] = TrackState(
            track_id=tid,
            centroid=centroid.copy(),
            velocity=np.zeros(2),
            uncertainty=20.0,
            bbox=bbox,
            trail=deque([tuple(centroid.astype(int))], maxlen=30),
        )
