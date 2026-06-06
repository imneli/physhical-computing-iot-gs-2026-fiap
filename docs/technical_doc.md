# Documentação Técnica — Orbital Guardian Vision Engine
## Global Solution FIAP 2026 — Indústria Espacial

**Integrantes:**
- RM 555499 — Matheus Rivera Montovaneli
- RM 555199 — João Marcelo Furtado Romero
- RM 555004 — André Nakamatsu Rocha

---

## 1. Problema Resolvido

### Contexto Espacial

Em Low Earth Orbit (LEO), existem mais de 36.000 objetos rastreados viajando a ~28.000 km/h. A probabilidade de colisão entre dois objetos (Pc) é calculada a partir de três variáveis:
- posição relativa (miss distance)
- velocidade relativa
- incerteza posicional (covariance ellipse)

A análise de conjunções — quando dois objetos se aproximam perigosamente — é o problema central de Space Situational Awareness (SSA). Em 2024, satélites Starlink executaram >50.000 manobras evasivas.

### Spinoff Terrestre

**O mesmo problema matemático ocorre em qualquer ambiente com múltiplos objetos em movimento:** portos marítimos, corredores de drones urbanos, veículos em cruzamentos. A diferença é que no espaço a tolerância ao erro é zero — e portanto a matemática que nasceu no espaço é *overkill* benéfico para aplicações terrestres.

Este projeto demonstra essa transferência tecnológica com visão computacional em tempo real.

---

## 2. Justificativa da Solução

A solução escolhida é **rastreamento multi-objeto com análise de risco de colisão** porque:

1. **Demonstrabilidade imediata:** qualquer movimento na câmera gera objetos rastreados e risco calculado — impacto visual imediato para o avaliador.
2. **Conexão direta com o tema:** implementa literalmente os mesmos algoritmos usados em SSA espacial, com mapeamento 1:1 explícito na interface.
3. **Duas inferências visuais:** rastreamento de objetos (detecção de movimento) + detecção de pose (MediaPipe) — supera o requisito de "pelo menos uma".
4. **Complexidade adequada:** não é trivial (supera um simples filtro de cor ou detector de face), mas não é inviável para o prazo do projeto.
5. **Modelo de negócio narrativo:** o HUD lateral apresenta informações em formato de produto B2B (painel de seguradoras, CDM para operadores), não apenas debug técnico.

---

## 3. Arquitetura da Aplicação

```
┌─────────────────────────────────────────────────────────────┐
│                    ORBITAL GUARDIAN                         │
│                    Vision Engine                            │
├───────────────┬─────────────────────────┬───────────────────┤
│  CAMADA 1     │       CAMADA 2          │    CAMADA 3        │
│  Ingestão     │    Propagação e         │    Decisão e       │
│  e Estado     │    Conjunção            │    Tradução        │
├───────────────┼─────────────────────────┼───────────────────┤
│ detector.py   │    tracker.py           │  visualizer.py    │
│ (MOG2)        │  (KalmanTracker)        │  (HUD, painel)    │
│               │                         │                   │
│ mediapipe     │    conjunction.py       │  draw_track()     │
│ (Pose)        │  (CPA/TCPA, Pc)         │  draw_hud_panel() │
└───────────────┴─────────────────────────┴───────────────────┘
         │                   │                      │
         ▼                   ▼                      ▼
    bboxes[]          TrackState[]          Frame renderizado
    fg_mask           ConjunctionEvent[]    + painel lateral
```

### Módulos

| Arquivo | Responsabilidade | Analogia Orbital |
|---|---|---|
| `detector.py` | Detecção de objetos em movimento via MOG2 | Radar / sensor de TLE |
| `tracker.py` | Rastreamento + filtro de Kalman + state vector | State vector + covariance |
| `conjunction.py` | CPA, TCPA, Pc, classificação de risco | SGP4 + CDM + Pc |
| `visualizer.py` | HUD, trilhas, elipses, painel de alertas | Dashboard operador/seguradora |
| `main.py` | Orquestração, captura, loop, CLI | Pipeline de ingestão |

---

## 4. Fluxo de Processamento

```
[Câmera / Vídeo / Demo sintética]
          │
          ▼
  ┌──────────────────┐
  │  1. CAPTURA      │  cv2.VideoCapture ou SyntheticScene
  └─────────┬────────┘
            │ frame BGR (H×W×3)
            ▼
  ┌──────────────────┐
  │  2. DETECÇÃO     │  MOG2 → morfologia → contornos → bboxes
  └─────────┬────────┘  (detector.py)
            │ [(x1,y1,x2,y2), ...]
            ▼
  ┌──────────────────┐
  │  3. TRACKING     │  Centroide → Kalman predict → associação
  └─────────┬────────┘  → Kalman update → TrackState[]
            │ confirmed TrackState[]
            ▼
  ┌──────────────────┐
  │  4. CONJUNÇÕES   │  CPA + Pc por todos os pares → ConjunctionEvent[]
  └─────────┬────────┘  (conjunction.py)
            │ [ConjunctionEvent, ...]  (ordenado por risco)
            ▼
  ┌──────────────────┐   ┌────────────────────┐
  │  5. POSE         │   │  (paralelo)         │
  │  (MediaPipe)     │   │  mp.Pose.process()  │
  └─────────┬────────┘   └──────────┬─────────┘
            │                       │
            └──────────┬────────────┘
                       │
                       ▼
  ┌──────────────────────────────────┐
  │  6. RENDERIZAÇÃO (visualizer.py) │
  │  - arcos de conjunção            │
  │  - draw_track (bbox, trilha,     │
  │    elipse, velocidade)           │
  │  - draw_pose_landmarks           │
  │  - draw_hud_panel                │
  └─────────────┬────────────────────┘
                │ frame renderizado
                ▼
         cv2.imshow() / VideoWriter
```

---

## 5. Pipeline de Visão Computacional

### 5.1 Background Subtraction (MOG2)

O `cv2.createBackgroundSubtractorMOG2` mantém um modelo adaptativo de Mistura de Gaussianas (Gaussian Mixture Model) do background de cada pixel. Ao receber um novo frame, pixels que diferem do modelo são marcados como foreground.

**Parâmetros escolhidos:**
- `history=300`: janela temporal longa para estabilidade
- `varThreshold=16.0`: sensibilidade balanceada (reduz falsos positivos de iluminação)
- `detectShadows=False`: desabilita detecção de sombras para velocidade

**Pós-processamento morfológico:**
1. `MORPH_OPEN (3×3)`: elimina pixels isolados de ruído
2. `MORPH_CLOSE (9×9)`: preenche buracos internos ao objeto
3. `dilate (5×5 × 2)`: expande regiões para capturar bordas

### 5.2 Filtro de Kalman

**Estado:** `[x, y, vx, vy]` — posição e velocidade

**Modelo de movimento:** velocidade constante (CWNA — Constant White Noise Acceleration)
```
x(t+1) = x(t) + vx(t)
y(t+1) = y(t) + vy(t)
```

**Covariância de incerteza:** `KalmanFilter.errorCovPost` — a diagonal cresce quando há misses (objeto não detectado), simulando a degradação do TLE orbital com o tempo.

### 5.3 Associação Track-Detecção

Algoritmo guloso de distância mínima (approximated Hungarian):
1. Calcula matriz de custo (distância euclidiana) entre predições e novas detecções
2. Associa cada track à detecção mais próxima dentro de `max_distance=100px`
3. Tracks não associados acumulam misses; detectadas sem track criam novos

### 5.4 Análise de Conjunções (CPA/TCPA)

Para cada par de objetos `(A, B)`:

```python
# Posição relativa e velocidade relativa
rel_pos = pos_B - pos_A
rel_vel = vel_B - vel_A

# Tempo do CPA: minimiza |rel_pos + rel_vel * t|²
# d/dt [|r + v*t|²] = 0  →  t* = -dot(r,v) / |v|²
t_star = -dot(rel_pos, rel_vel) / dot(rel_vel, rel_vel)

# Distância no CPA
cpa_pos = rel_pos + rel_vel * t_star
cpa_distance = |cpa_pos|
```

### 5.5 Estimativa de Probabilidade de Colisão (Pc)

Baseada na abordagem de **inferência sobre miss distance** (Balch et al., Royal Society 2019) em vez do Pc clássico, que sofre de "false confidence" com dados ruidosos:

```python
# Gaussiana combinada das incertezas de A e B
combined_sigma = sqrt(sigma_A² + sigma_B²)

# P(miss_distance < hard_body_radius)
# Usa sigmoid como aproximação da CDF normal
z = (hard_body - cpa_distance) / combined_sigma
Pc = 0.5 * (1 + tanh(z * 1.2))
```

### 5.6 MediaPipe Pose

`mp.solutions.pose.Pose` detecta 33 landmarks corporais em cada frame. Usado como segunda inferência visual independente — demonstra que o pipeline pode incorporar múltiplas fontes de dado (análogo à ingestão de múltiplos sensores na engine orbital).

---

## 6. Possíveis Melhorias Futuras

### Curto prazo (próximas sprints)
- **YOLO v8 como detector:** substituir MOG2 por detector neural para objetos específicos (veículos, drones, navios em imagem de satélite)
- **Hungarian Algorithm completo:** LAPJV para associação ótima de tracks em cenários com muitos objetos
- **Kalman 6D:** adicionar aceleração ao state vector para movimentos não-lineares

### Médio prazo (produto)
- **Integração AIS real:** substituir câmera por stream AIS do MarineTraffic para uso portuário
- **Remote ID integration:** capturar broadcasts de drones Anac-compliant em vez de câmera
- **Dashboard web:** FastAPI + WebSocket + Three.js para visualização 3D no navegador

### Longo prazo (plataforma Orbital Guardian completa)
- **Dados TLE reais:** integrar Space-Track.org API e SGP4 (biblioteca `sgp4` Python)
- **Multi-câmera fusion:** combinar visão computacional com AIS + Remote ID + telemetria
- **Scoring atuarial:** exportar risk_score para API REST consumível por seguradoras
- **Alert pipeline:** integrar com Twilio / PagerDuty para notificações críticas

---

## 7. Referências Técnicas

- OpenCV MOG2: https://docs.opencv.org/4.x/d7/d7b/classcv_1_1BackgroundSubtractorMOG2.html
- OpenCV Kalman Filter: https://docs.opencv.org/4.x/dd/d6a/classcv_1_1KalmanFilter.html
- MediaPipe Pose: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
- Balch et al. (2019) — "Satellite conjunction analysis and the false confidence theorem": https://royalsocietypublishing.org/doi/10.1098/rspa.2018.0565
- ESA dSGP4: https://github.com/esa/dSGP4
- DCPA/TCPA formulação: IMO COLREGs, Rule 16 — Action by give-way vessel
