"""
conjunction.py
Orbital Guardian — Camada 2: Propagação e Conjunção
Calcula Closest Point of Approach (CPA) entre pares de objetos rastreados
e estima probabilidade de colisão — análogo terrestre do SGP4 + Pc orbital.
"""

import numpy as np
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tracker import TrackState


@dataclass
class ConjunctionEvent:
    """Evento de conjunção entre dois objetos."""
    id_a: int
    id_b: int
    cpa_distance: float     # distância no ponto de maior aproximação (px)
    tcpa_frames: float      # frames até o CPA
    risk_score: float       # 0–1, análogo ao Pc orbital
    risk_level: str         # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    miss_distance: float    # distância atual entre os objetos (px)


# Thresholds análogos aos da indústria espacial (escalonados para pixels)
RISK_THRESHOLDS = {
    "CRITICAL": 40,    # Pc > 1e-2 no espaço → < 40px
    "HIGH":     80,    # Pc > 1e-3           → < 80px
    "MEDIUM":   150,   # Pc > 1e-4           → < 150px
    "LOW":      300,   # zona de monitoramento
}

RISK_COLORS = {
    "CRITICAL": (0,   0,   255),   # vermelho
    "HIGH":     (0,   100, 255),   # laranja
    "MEDIUM":   (0,   200, 255),   # amarelo
    "LOW":      (0,   255, 100),   # verde
}


def compute_cpa(
    pos_a: np.ndarray,
    vel_a: np.ndarray,
    pos_b: np.ndarray,
    vel_b: np.ndarray,
    horizon_frames: int = 30,
) -> tuple[float, float]:
    """
    Calcula Closest Point of Approach (CPA) entre dois objetos em movimento.

    Usa o mesmo framework matemático do DCPA/TCPA marítimo e
    do miss-distance orbital: projeta as posições com velocidade
    constante e encontra o mínimo da distância relativa.

    Returns:
        (cpa_distance_px, tcpa_in_frames)
    """
    rel_pos = pos_b - pos_a
    rel_vel = vel_b - vel_a

    speed_sq = np.dot(rel_vel, rel_vel)
    if speed_sq < 1e-6:
        # Objetos estacionários — distância atual é o CPA
        return float(np.linalg.norm(rel_pos)), 0.0

    # t* = -dot(r, v) / |v|²   → tempo do CPA
    t_star = -np.dot(rel_pos, rel_vel) / speed_sq
    t_star = float(np.clip(t_star, 0, horizon_frames))

    cpa_pos = rel_pos + rel_vel * t_star
    cpa_dist = float(np.linalg.norm(cpa_pos))
    return cpa_dist, t_star


def estimate_pc(
    cpa_distance: float,
    uncertainty_a: float,
    uncertainty_b: float,
) -> float:
    """
    Estima probabilidade de colisão usando inferência sobre miss distance —
    a abordagem moderna que evita o "false confidence" do Pc clássico
    (Balch et al., Royal Society 2019).

    Modela a distribuição como Gaussiana combinada das incertezas,
    e calcula P(miss_distance < hard_body_radius).

    Aqui usamos hard_body_radius = 20px como proxy para o tamanho do objeto.
    """
    combined_sigma = np.sqrt(uncertainty_a**2 + uncertainty_b**2)
    hard_body = 20.0   # raio do "corpo" do objeto (px)

    if combined_sigma < 1e-3:
        return 1.0 if cpa_distance < hard_body else 0.0

    # Integral da Gaussiana: P(d < hard_body | cpa, sigma)
    # Simplificação: modelo 1D da distribuição da distância de miss
    z = (hard_body - cpa_distance) / combined_sigma
    pc = float(0.5 * (1 + np.tanh(z * 1.2)))  # sigmoid aproxima CDF normal
    return float(np.clip(pc, 0.0, 1.0))


def classify_risk(cpa_distance: float, pc: float) -> str:
    """Classifica o nível de risco por distância e Pc."""
    if cpa_distance < RISK_THRESHOLDS["CRITICAL"] or pc > 0.5:
        return "CRITICAL"
    if cpa_distance < RISK_THRESHOLDS["HIGH"] or pc > 0.1:
        return "HIGH"
    if cpa_distance < RISK_THRESHOLDS["MEDIUM"] or pc > 0.01:
        return "MEDIUM"
    if cpa_distance < RISK_THRESHOLDS["LOW"]:
        return "LOW"
    return "LOW"


def analyze_conjunctions(
    tracks: list["TrackState"],
    horizon_frames: int = 30,
) -> list[ConjunctionEvent]:
    """
    Analisa todas as combinações de pares de objetos rastreados
    e retorna lista de conjunções ordenada por risco decrescente.
    Análogo ao CDM (Conjunction Data Message) da indústria espacial.
    """
    events = []
    n = len(tracks)

    for i in range(n):
        for j in range(i + 1, n):
            a, b = tracks[i], tracks[j]

            cpa_dist, tcpa = compute_cpa(
                a.centroid, a.velocity,
                b.centroid, b.velocity,
                horizon_frames,
            )
            miss_dist = float(np.linalg.norm(a.centroid - b.centroid))
            pc = estimate_pc(cpa_dist, a.uncertainty, b.uncertainty)
            level = classify_risk(cpa_dist, pc)

            # Atualiza risk_score nos próprios tracks (para visualização)
            max_score = max(a.risk_score, pc)
            a.risk_score = max_score
            b.risk_score = max_score

            event = ConjunctionEvent(
                id_a=a.track_id,
                id_b=b.track_id,
                cpa_distance=cpa_dist,
                tcpa_frames=tcpa,
                risk_score=pc,
                risk_level=level,
                miss_distance=miss_dist,
            )
            events.append(event)

    # Ordena por risco decrescente (maior Pc primeiro)
    events.sort(key=lambda e: e.risk_score, reverse=True)
    return events
