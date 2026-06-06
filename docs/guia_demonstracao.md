# Guia de Demonstração — Orbital Guardian Vision Engine
## Para avaliação em aula ou gravação de vídeo

---

## 1. Abertura do Projeto

```bash
# 1. Clone ou acesse a pasta do projeto
cd orbital-guardian-cv

# 2. Verifique o Python
python --version   # precisa ser 3.10+

# 3. Instale dependências
pip install -r requirements.txt

# 4. Confirme instalação
python -c "import cv2, mediapipe, numpy; print('OK')"
```

---

## 2. Como Executar

### Opção A — Demo sem câmera (RECOMENDADO para avaliação)
```bash
python main.py --demo
```
Abre cena sintética com 5 objetos em trajetórias pré-programadas,
incluindo duas rotas de colisão direta. Funciona em qualquer computador.

### Opção B — Webcam com detecção de movimento
```bash
python main.py
```
Move os seus objetos na frente da câmera (caneta, mão, copo).
Cada objeto detectado ganha um ID e é rastreado.

### Opção C — Demo + MediaPipe Pose
```bash
python main.py --demo --pose
```
*(pose funciona melhor com --source 0, usando a webcam real)*

### Opção D — Gravar saída
```bash
python main.py --demo --save orbital_guardian_demo.avi
```

---

## 3. O Que Mostrar no Vídeo

### Sequência recomendada:

**[0:00 – 0:05]** Abrir terminal limpo, digitar o comando ao vivo:
```bash
python main.py --demo
```

**[0:05 – 0:30]** Mostrar a tela com a cena rodando:
- Apontar para os 5 objetos rastreados (caixas + IDs OBJ-01 a OBJ-05)
- Mostrar as trilhas de movimento (rastro colorido)
- Mostrar as elipses de incerteza

**[0:30 – 1:00]** Focar no painel lateral direito:
- Explicar cada seção: SYSTEM STATUS, TOP CONJUNCTIONS, RISK LEVELS
- Apontar para uma linha de HIGH/CRITICAL e explicar o que significa CPA e Pc

**[1:00 – 1:30]** Demonstrar os níveis de risco:
- Quando dois objetos se aproximam, a linha entre eles muda de cor
- Verde → Amarelo → Laranja → Vermelho
- O painel atualiza em tempo real

**[1:30 – 2:00]** Demonstrar interações ao vivo:
```
Tecla S → screenshot salvo
Tecla R → reset do tracker (os IDs recomençam)
Tecla SPACE → pausa (mostra "PAUSED")
Tecla SPACE → retoma
```

**[2:00 – 2:30]** Se tiver webcam disponível:
```bash
# Abre segunda janela com webcam
python main.py --pose
```
Mostrar pose landmarks sendo detectados em tempo real.

---

## 4. Testes a Realizar

### Teste 1 — Colisão frontal (automático no demo)
Na cena demo, dois objetos entram em rota de colisão direta.
Observar a linha entre eles mudar de LOW → MEDIUM → HIGH → CRITICAL.

### Teste 2 — Reset e re-identificação
Pressione `R` — o tracker reseta e os IDs recomeçam do 1.
Demonstra que o sistema não "cola" na memória de frames anteriores.

### Teste 3 — Screenshot como CDM
Pressione `S` quando um evento CRITICAL estiver ativo.
Abrir a imagem salva e mostrar que é um "snapshot" do painel de risco.

### Teste 4 — Modo webcam (se disponível)
Mover dois objetos (caneta, mão) em direção um ao outro na frente da câmera.
O sistema deve detectar e calcular o risco entre eles.

### Teste 5 — MediaPipe Pose (se disponível)
```bash
python main.py --source 0 --pose
```
Levantar o braço, dobrar o cotovelo.
Mostrar os 33 landmarks sendo rastreados sobre o corpo.

---

## 5. Como Evidenciar Cada Inferência Visual

| Requisito | Como evidenciar |
|---|---|
| Detecção de objetos | Bboxes coloridas com OBJ-ID sobre cada objeto detectado |
| Rastreamento | Trilha de histórico mostrando o caminho percorrido |
| Estimativa de velocidade | Seta verde (vetor de velocidade) saindo do centro do objeto |
| Incerteza posicional | Elipse ao redor do objeto (cresce quando há oclusão) |
| Análise de conjunção | Linha colorida entre objetos com distância e nível de risco |
| Probabilidade de colisão | Campo `Pc=X.XXe-0X` no painel e no arco de conjunção |
| Detecção de pose (MediaPipe) | Esqueleto de 33 pontos sobre o corpo (com --pose) |

---

## 6. Troubleshooting Rápido

**Janela não abre:**
```bash
# Linux/WSL — adicionar display
export DISPLAY=:0
python main.py --demo
```

**MediaPipe não instala:**
```bash
pip install mediapipe --upgrade
```

**Câmera não detectada:**
```bash
# Testar índice da câmera
python main.py --source 1
# ou
python main.py --source 2
```

**Demo muito rápido/lento:**
- Editar `horizon_frames=30` em `main.py` linha `events = analyze_conjunctions(...)`
- Aumentar para 60 para ver mais conjunções

---

## 7. Checklist Final Antes da Entrega

- [ ] `python main.py --demo` executa sem erros
- [ ] Janela abre com HUD completo (objetos + painel)
- [ ] Pelo menos um evento CRITICAL ou HIGH aparece durante a demo
- [ ] MediaPipe instalado e testado com `python main.py --pose`
- [ ] Screenshot salvo (`S` durante execução)
- [ ] Vídeo gravado: `python main.py --demo --save demo_final.avi`
- [ ] README.md está completo e instruções funcionam
- [ ] Documentação técnica revisada
- [ ] Nomes e RMs na documentação conferidos
