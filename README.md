# 🛰️ Orbital Guardian — Vision Engine

> **Global Solution FIAP 2026 — Tema: Indústria Espacial**
> Plataforma de inteligência de risco de trajetória — nascida em órbita, aplicada na Terra.

---

## 👥 Integrantes

| RM        | Nome                        |
| --------- | --------------------------- |
| RM 555499 | Matheus Rivera Montovaneli  |
| RM 555199 | João Marcelo Furtado Romero |
| RM 555004 | André Nakamatsu Rocha       |

---

## 🎯 Objetivo

O **Orbital Guardian Vision Engine** demonstra, em tempo real e com captura de vídeo, a **Camada 1 e 2** da engine de risco de colisão do Orbital Guardian:

1. **Detecção** de objetos em movimento (Background Subtraction MOG2)
2. **Rastreamento** multi-objeto com identidade persistente (Kalman + centroide)
3. **Análise de conjunções** — cálculo de CPA (Closest Point of Approach) e probabilidade de colisão análoga ao `Pc` orbital
4. **Visualização HUD** com painel de alertas priorizados por nível de risco
5. **Detecção de pose corporal** via MediaPipe (segunda inferência visual)

Este projeto é o spinoff computacional do conceito Orbital Guardian: a mesma engine matemática que resolve colisões em LEO (velocidade 28.000 km/h, incerteza em km) aplicada a objetos visíveis por câmera — portos, drones, veículos, pessoas.

---

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Versão | Papel                                          |
| ---------- | ------ | ---------------------------------------------- |
| Python     | 3.10+  | Linguagem principal                            |
| OpenCV     | 4.8+   | Captura, processamento de imagem, visualização |
| MediaPipe  | 0.10+  | Detecção de pose corporal (landmarks)          |
| NumPy      | 1.24+  | Álgebra linear, operações vetoriais            |

---

## 📦 Bibliotecas Utilizadas

- `cv2.createBackgroundSubtractorMOG2` — subtração de background adaptativa
- `cv2.KalmanFilter` — filtro de Kalman para predição de movimento
- `cv2.findContours` — extração de contornos para detecção de objetos
- `mediapipe.solutions.pose` — detecção de 33 landmarks corporais
- `numpy` — álgebra vetorial para CPA/TCPA e estimativa de incerteza

---

## ▶️ Como Executar

### Pré-requisitos

```bash
# Python 3.10 ou superior
python --version

# Clonar o repositório
git clone https://github.com/matheusmontovaneli/orbital-guardian-cv.git
cd orbital-guardian-cv
```

### Instalação das dependências

```bash
pip install -r requirements.txt
```

### Execução

```bash
# Modo demo (sem câmera — recomendado para avaliação)
python main.py --demo

# Webcam padrão
python main.py

# Segunda câmera
python main.py --source 1

# Arquivo de vídeo
python main.py --source caminho/para/video.mp4

# Ativar detecção de pose (MediaPipe)
python main.py --pose

# Demo com gravação de vídeo
python main.py --demo --save output.avi

# Demo + pose + gravação (modo completo)
python main.py --demo --pose --save demo_completo.avi
```

### Teclas durante execução

| Tecla       | Ação                                 |
| ----------- | ------------------------------------ |
| `Q` / `ESC` | Encerrar                             |
| `P`         | Toggle MediaPipe Pose                |
| `D`         | Toggle máscara de debug (foreground) |
| `R`         | Resetar tracker                      |
| `S`         | Screenshot do frame atual            |
| `SPACE`     | Pausar / Retomar                     |

---

## 📁 Estrutura do Projeto

```
orbital-guardian-cv/
│
├── main.py                  # Entry point — captura, loop, pipeline completo
│
├── src/
│   ├── __init__.py
│   ├── detector.py          # Detecção de movimento (MOG2 + contornos)
│   ├── tracker.py           # Rastreamento multi-objeto (Kalman + centroide)
│   ├── conjunction.py       # Análise de conjunções — CPA, Pc, CDM
│   └── visualizer.py        # HUD — renderização de tracks, painel, arcos
│
├── docs/
│   └── technical_doc.md     # Documentação técnica completa
│
├── assets/                  # Capturas de tela para README
│
├── requirements.txt
└── README.md
```

---

## 🖥️ Demonstração

### O que você verá na tela

```
┌─────────────────────────────────────────────────────────┬────────────────────┐
│                                                          │  ORBITAL GUARDIAN  │
│  [Cena com objetos rastreados]                           │  Vision Engine v1.0│
│                                                          │                    │
│  OBJ-01 ──────────────────────────────► OBJ-02          │  SYSTEM STATUS     │
│   ↑ trilha de movimento                 ↑ vetor pred.   │  Objects:   5      │
│                                                          │  Conj.:     3      │
│  ┄┄┄┄┄┄[MEDIUM] 120px┄┄┄┄┄┄┄┄┄┄┄       elipse incert. │  FPS:       28.4   │
│                                                          │                    │
│  ████ OBJ-03 em rota de colisão ████                     │  TOP CONJUNCTIONS  │
│  ══════════════════[HIGH]══════════                      │  [CRI] 01x02       │
│         arco de CPA — risco alto                         │    CPA=38px Pc=... │
│                                                          │  [MED] 03x04       │
│  ○ OBJ-04    ○ OBJ-05                                    │                    │
│                                                          │  RISK LEVELS       │
│                                                          │  CRITICAL < 40px   │
│  DEMO MODE                           FRAME 00342         │  HIGH     < 80px   │
└─────────────────────────────────────────────────────────┴────────────────────┘
```

### Mapeamento Espaço → Terrestre

| Conceito Espacial             | Implementação no Projeto              |
| ----------------------------- | ------------------------------------- |
| TLE (Two-Line Element)        | Bounding box detectada pelo MOG2      |
| SGP4 (propagação orbital)     | Filtro de Kalman (`cv2.KalmanFilter`) |
| Covariance ellipse            | Elipse de incerteza posicional        |
| Conjunction Data Message      | Painel HUD lateral com top conjunções |
| Probabilidade de Colisão (Pc) | `risk_score` baseado em miss-distance |
| Manobra evasiva               | Alerta colorido + linha de CPA        |

## 📄 Licença

Projeto desenvolvido para fins acadêmicos — Global Solution FIAP 2026.
