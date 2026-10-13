# base_landing_vision — Guia de estudo e uso

Pacote ROS 2 (Python) para **detectar bases de pouso** com **webcam**, **ZED** e
(de brinde) a **OAK4-S**, usando dois métodos:

| Método | Nó | Entrega | Precisa de |
|---|---|---|---|
| Marcador **ArUco** + PnP | `aruco_node` | pose 6-DoF (posição + orientação) em metros | câmera calibrada + tamanho real do marcador |
| **Cor (HSV) + forma** | `color_base_node` | centroide em pixels; posição 3D com profundidade (ZED) ou com diâmetro conhecido | limiares HSV ajustados |

E as ferramentas para o **protocolo de medição** do relatório (Seção 5.2):
`depth_eval_node` coleta N amostras por distância e grava média, desvio padrão,
erro, RMSE e latência em CSV.

> O guia foi escrito para vocês **aprenderem fazendo**. Cada etapa tem uma parte
> "Entenda", uma parte "Faça" e **exercícios**. Não pule os exercícios: são eles
> que viram resultados e discussão no relatório.

---

## 0. Mapa do pacote

```
base_landing_vision/
├── base_landing_vision/
│   ├── core/                  ← VISÃO PURA (sem ROS) — leia primeiro
│   │   ├── aruco_compat.py    API ArUco igual em OpenCV 4.5 / 4.6 / 4.7+ / 5
│   │   ├── pose.py            PnP, quatérnios, ambiguidade de pose
│   │   ├── aruco_detection.py detector ArUco com tamanho por ID
│   │   ├── color_detection.py HSV + morfologia + filtros de forma
│   │   ├── depth.py           profundidade robusta (mediana) e deprojeção
│   │   └── calibration_io.py  lê/grava calibração no formato do ROS
│   ├── webcam_node.py         publica webcam + CameraInfo
│   ├── aruco_node.py          ArUco → PoseStamped, TF, debug, latência
│   ├── color_base_node.py     cor/forma → ponto 3D (parâmetros com sliders)
│   ├── depth_eval_node.py     protocolo de medição → CSV
│   ├── ros_utils.py
│   └── tools/                 gen_marker, calibrate_camera, hsv_tuner
├── launch/  webcam.launch.py  zed.launch.py  generic_camera.launch.py
├── config/  aruco.yaml  color_base.yaml  webcam_calibration_EXEMPLO.yaml
└── test/    testes com imagens sintéticas de pose conhecida (pytest)
```

**Por que separar `core/` dos nós?** A lógica de visão fica testável sem ROS e
sem câmera (`pytest`), e os nós ficam finos: só convertem mensagens e chamam o
núcleo. Se um dia a lógica migrar para outro sistema (ex.: rodar na OAK), o
núcleo vai junto.

Fluxo de dados (webcam):

```
 webcam_node ──/webcam/image_raw────┐
             └─/webcam/camera_info──┤
                                    ▼
                              aruco_node ──/aruco_detector/target_pose (PoseStamped)
                                    │     ─/aruco_detector/poses (PoseArray)
                                    │     ─TF webcam_optical_frame → aruco_<id>
                                    │     ─/aruco_detector/latency_ms, processing_ms
                                    │     ─/aruco_detector/debug_image
                                    ▼
                             depth_eval_node ── resumo.csv + amostras_*.csv
```

Na ZED, a entrada vem do `zed_wrapper` e há um tópico a mais (`depth`), que
habilita `target_depth_stereo` e `target_point_depth`.

---

## 1. Instalação

O projeto do drone usa **ROS 2 Humble**. O pacote foi testado com as versões do
Humble (Python 3.10 + OpenCV 4.5.4) e também com OpenCV 4.6 e 5.

**No laboratório (Humble instalado no sistema):**

```bash
source /opt/ros/humble/setup.bash
sudo apt install ros-humble-cv-bridge ros-humble-tf2-ros ros-humble-rqt-image-view \
                 ros-humble-rqt-reconfigure ros-humble-rqt-plot ros-humble-camera-calibration \
                 python3-opencv python3-yaml python3-pytest v4l-utils
cd ~/drone_ws
colcon build --symlink-install --packages-select base_landing_vision
source install/setup.bash
```

**Em casa (Ubuntu 24.04, Humble dentro do Docker):** o workspace `drone_ws`
traz `docker/Dockerfile` e `docker-compose.yml`. Dentro do contêiner, os
comandos são os mesmos do laboratório (o `apt install` já vem feito na imagem).

```bash
cd ~/drone_ws
xhost +local:            # libera as janelas gráficas para o contêiner
docker compose build     # 1ª vez: baixa e monta a imagem
docker compose up -d
docker compose exec ros bash
# agora dentro do contêiner:
colcon build --symlink-install --packages-select base_landing_vision
source install/setup.bash
```

`--symlink-install` faz com que mudanças nos `.py` valham sem recompilar
(só precisa recompilar ao adicionar arquivos novos de launch/config).

**Cuidado:** não instale `opencv-python` via `pip` no mesmo ambiente do ROS. O
`cv_bridge` é compilado contra o OpenCV/NumPy do sistema, e misturar versões
causa erros estranhos de importação.

Rode os testes (não precisam de câmera):

```bash
cd ~/drone_ws/src/base_landing_vision && python3 -m pytest test/ -v
```

---

## 2. Etapa 1 — Webcam e primeira detecção

### Entenda
Um marcador ArUco é um quadrado preto com uma matriz de bits por dentro. O
detector: (1) binariza a imagem com limiar adaptativo, (2) acha contornos
quadriláteros, (3) corrige a perspectiva e lê os bits, (4) confere o código
no dicionário (com correção de erros). Saem os **4 cantos em pixels** e o **ID**.

### Faça
```bash
# 1) gere e imprima um marcador (escala 100%!)
ros2 run base_landing_vision gen_marker --id 0 1 --size-mm 150 --out ~/marcadores

# 2) suba webcam + detector (com a calibração de EXEMPLO)
ros2 launch base_landing_vision webcam.launch.py

# 3) veja a imagem anotada
ros2 run rqt_image_view rqt_image_view /aruco_detector/debug_image

# 4) espie as mensagens
ros2 topic echo /aruco_detector/target_pose
ros2 topic hz /webcam/image_raw
```

### Exercícios
1. **Dicionário.** Gere marcadores `DICT_4X4_50` e `DICT_6X6_250` do mesmo
   tamanho. A que distância máxima cada um ainda é detectado? Por que bits
   maiores (4×4) vão mais longe? (Dica: quantos pixels cada bit ocupa.)
2. **Zona quieta.** Recorte a margem branca de um marcador e cole numa
   superfície escura. O que acontece? Por quê?
3. **Desfoque.** Mova o marcador rápido. Teste `corner_refinement:=contour` vs
   `subpix` (no `config/aruco.yaml`).

---

## 3. Etapa 2 — Calibração da câmera (o passo mais importante)

### Entenda
O modelo pinhole liga um ponto 3D `(X, Y, Z)` no referencial da câmera ao pixel `(u, v)`:

```
u = fx · X/Z + cx          K = | fx  0  cx |
v = fy · Y/Z + cy              |  0 fy  cy |
                               |  0  0   1 |
```

`fx, fy` são a distância focal **em pixels**; `(cx, cy)` é o ponto principal.
Lentes reais também **distorcem** (coeficientes `D = k1 k2 p1 p2 k3`). Sem `K`
correto, **toda medida em metros sai errada**: a calibração de exemplo do
pacote é só para o pipeline rodar.

### Faça
Imprima um tabuleiro de xadrez (ex.: 10×7 casas = **9×6 cantos internos**),
cole numa placa rígida e **meça a casa** com régua.

Opção A, ferramenta deste pacote (mostra tudo o que acontece):
```bash
ros2 run base_landing_vision calibrate_camera --camera 0 --cols 9 --rows 6 \
     --square 0.025 --width 640 --height 480 --out ~/webcam_calibration.yaml
# ESPAÇO salva quadro (20–40 vezes, variando posição/inclinação), C calibra
```

Opção B, ferramenta oficial do ROS (com o `webcam_node` rodando):
```bash
ros2 run camera_calibration cameracalibrator --size 9x6 --square 0.025 \
     --ros-args -r image:=/webcam/image_raw -p camera:=/webcam
# ao final, "SAVE" gera /tmp/calibrationdata.tar.gz com ost.yaml (mesmo formato)
```

Depois use:
```bash
ros2 launch base_landing_vision webcam.launch.py \
     calibration_file:=$HOME/webcam_calibration.yaml marker_length:=0.150
```

**Critérios:** erro RMS < 0,5 px é bom; > 1 px, refaça. Calibre **na mesma
resolução** que vai usar. Cubra os **cantos** da imagem, onde a distorção é maior.

### Exercícios
4. Calcule o campo de visão a partir de `fx`: `FOV_h = 2·atan(largura / (2·fx))`
   (a ferramenta já imprime). Compare com a especificação do fabricante.
5. Calibre duas vezes com conjuntos de fotos diferentes. Quanto `fx` varia? Isso
   é uma estimativa da **incerteza** da calibração; registre no relatório.

---

## 4. Etapa 3 — Pose do marcador (PnP)

### Entenda
Conhecemos os 4 cantos **no marcador** (em metros, pelo tamanho real `L`) e
**na imagem** (pixels). O PnP acha `R` e `t` que levam um no outro. O resultado
fica no **referencial óptico** da câmera:

```
x → direita na imagem     y → para baixo     z → para frente (profundidade)
```

`t.z` é a profundidade; `‖t‖` é a distância até o centro do marcador.

**Por que a profundidade é a coordenada menos precisa?** Pelo modelo pinhole, o
lado aparente do marcador em pixels é `s = fx·L/z`. Derivando:

```
σ_z ≈ z² · σ_s / (fx · L)
```

Ou seja, o erro **cresce com o quadrado da distância** e **cai com marcadores
maiores**. Compare com a fórmula da visão estéreo, `σ_z ≈ z²·σ_d/(fx·B)`, onde
`B` é a distância entre as lentes (*baseline*). **O lado do marcador faz o papel
da baseline.** Esse paralelo dá uma boa discussão para o relatório (Etapa 4).

**Ambiguidade.** Com 4 pontos coplanares quase sempre há **duas** poses
plausíveis. Visto de longe ou bem de frente, o marcador "pisca" entre elas. O nó
avisa quando `ambiguity_ratio < 1.5`.

> **Nota técnica (aprendizado real deste projeto):** os testes sintéticos do
> pacote mostraram que o solver `SOLVEPNP_IPPE_SQUARE` **do OpenCV 5** devolve
> uma pose espelhada quando o marcador está exatamente de frente (no 4.6 ele
> acerta). Por isso `pose.py` gera candidatos com IPPE, SQPnP e iterativo, refina
> com Levenberg-Marquardt e escolhe o de menor erro de reprojeção. Moral: **teste
> com verdade de campo conhecida** antes de confiar numa biblioteca.

### Faça
```bash
# RViz: Fixed Frame = webcam_optical_frame; adicione "TF" e "Pose" (/aruco_detector/target_pose)
rviz2
# gráfico ao vivo da profundidade:
ros2 run rqt_plot rqt_plot /aruco_detector/target_depth_pnp/data
```

### Exercícios
6. **Sensibilidade ao tamanho.** Informe `marker_length` 10% maior que o real.
   Quanto muda `z`? Explique pela fórmula `s = fx·L/z`. (Por isso o guia insiste:
   **meça o quadrado impresso**.)
7. **Erro × distância.** Com a trena, colete 0,5 / 1 / 2 / 3 m (Etapa 5). O
   desvio padrão cresce como `z²`? Faça um gráfico log-log e meça a inclinação
   (deve dar perto de 2).
8. **Ambiguidade.** Afaste até aparecer o aviso. Incline o marcador ~30°: o aviso some?
9. **Base com dois marcadores** (para pouso): um grande (visível do alto) e um
   pequeno (visível de perto, quando o grande sai do quadro). Configure
   `marker_lengths: "0:0.40, 1:0.10"` e `target_id: -1`. O que acontece na
   transição? Como vocês combinariam as duas poses?

---

## 5. Etapa 4 — ZED

### Entenda
A ZED é **estéreo**: duas câmeras com baseline conhecida. O SDK calcula a
disparidade na **GPU do computador anfitrião** (é exatamente a arquitetura
"processa no host" do relatório) e publica:

- imagem retificada da esquerda (`rgb/...`), já sem distorção (`D ≈ 0`);
- `depth/depth_registered`: mapa **32FC1 em metros**, alinhado pixel a pixel com
  a imagem colorida. `NaN`/`inf` = sem medida.

Então, para a mesma base, temos **duas estimativas independentes** de `z`:
PnP (monocular, usa o tamanho do marcador) e estéreo (usa a disparidade). O
`aruco_node` publica as duas. É o experimento central da comparação.

A profundidade estéreo é lida como a **mediana** dos pixels dentro do marcador
(polígono encolhido 40% para não pegar a borda, onde a profundidade "vaza" para
o fundo).

### Faça
Pré-requisitos: ZED SDK + CUDA + `zed_ros2_wrapper` instalados (siga a
documentação da Stereolabs para a sua versão).

```bash
# tudo junto (sobe a ZED também):
ros2 launch base_landing_vision zed.launch.py camera_model:=zed2i

# ZED já rodando (ex.: no drone), só o detector:
ros2 launch base_landing_vision zed.launch.py start_zed:=false

# confira os nomes dos tópicos da sua versão do wrapper:
ros2 topic list | grep zed
#   .../rgb/color/rect/image   → topic_style:=new  (wrapper ≥ 5.1, padrão)
#   .../rgb/image_rect_color   → topic_style:=old

ros2 run rqt_plot rqt_plot /aruco_detector/target_depth_pnp/data \
                           /aruco_detector/target_depth_stereo/data
```

### Exercícios
10. **PnP × estéreo.** Plote as duas curvas enquanto se afasta da base. Onde elas
    divergem? Qual é mais ruidosa perto, e qual longe? Relacione com `L` (lado do
    marcador) e `B` (baseline da ZED, veja a especificação do seu modelo).
11. **Resolução.** Rode a ZED em HD720 e HD1080. O alcance de detecção do ArUco
    muda? E a latência (`/aruco_detector/latency_ms`)?
12. **Modos de profundidade** da ZED (ex.: PERFORMANCE / NEURAL): o que muda na
    precisão e no consumo de GPU (`nvidia-smi`)?

---

## 6. Etapa 5 — Protocolo de medição (relatório, Seção 5.2)

```bash
# terminal 1: câmera + detector + avaliador
ros2 launch base_landing_vision webcam.launch.py eval:=true \
     calibration_file:=$HOME/webcam_calibration.yaml marker_length:=0.150
# (ou: zed.launch.py eval:=true)

# terminal 2: para cada distância medida com trena
ros2 param set /depth_eval ground_truth_m 0.5
ros2 service call /depth_eval/capture std_srvs/srv/Trigger
# ... espere "GT=0.500 m | PnP z = ..." no terminal 1, mova a base e repita para 1, 2, 3, 5 m
```

Saída em `~/base_landing_results/`:
- `resumo.csv`, uma linha por coleta: média, desvio padrão, erro, RMSE (PnP e
  estéreo), latência média e p95;
- `amostras_<camera>_<metodo>_<dist>.csv` com as 30 amostras brutas.

**De onde medir com a trena?** Do **centro óptico** (na ZED, a lente
**esquerda**) até o plano do marcador, com o marcador perpendicular ao eixo
óptico. Se medir da carcaça, anote o deslocamento e corrija. Erro de alguns mm
aqui já aparece no resultado a 0,5 m.

**Latência:** `latency_ms = agora − stamp da imagem`. Na webcam o stamp é dado
pelo `webcam_node` logo após a captura, então não inclui o atraso do sensor/USB.
Na ZED o stamp vem do driver. Declarem isso no relatório: a latência medida aqui
vai do *carimbo de tempo* até a detecção. Para medir o atraso de verdade,
fim a fim, um método clássico é filmar um cronômetro na tela e comparar com o
valor mostrado na imagem capturada.

Análise sugerida (Python):
```python
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("~/base_landing_results/resumo.csv")
for (lab, met), g in df.groupby(["label", "method"]):
    plt.errorbar(g.ground_truth_m, g.pnp_z_err*1000, yerr=g.pnp_z_std*1000, label=f"{lab} PnP", capsize=3)
z = df[df.stereo_n > 0]
plt.errorbar(z.ground_truth_m, z.stereo_z_err*1000, yerr=z.stereo_z_std*1000, label="ZED estéreo", capsize=3)
plt.xlabel("distância real (m)"); plt.ylabel("erro (mm)"); plt.legend(); plt.grid(); plt.show()
```

---

## 7. Etapa 6 — Segundo método: cor + forma (sem marcador)

### Entenda
Ver `core/color_detection.py`. HSV separa **matiz** (H) de **luminosidade** (V),
então o limiar em H tolera melhor variações de luz. No OpenCV, `H ∈ [0, 179]`, e
o **vermelho fica nas duas pontas**: com `h_min > h_max` o código entende a faixa
"dando a volta" (ex.: 170→179 ∪ 0→10). Depois: abertura (tira pontinhos),
fechamento (fecha buracos), contornos e filtros geométricos:

- **circularidade** `4πA/P²`: círculo ≈ 1, quadrado ≈ 0,785, formas alongadas → 0;
- **solidez** `A / A_fecho_convexo`: formas "cheias" ≈ 1;
- **vértices** do polígono aproximado (`approxPolyDP`).

Para obter metros: com a ZED, mediana da profundidade dentro do contorno →
deprojeção `X = (u−cx)·Z/fx`. Sem estéreo, se o diâmetro real `D` da base for
conhecido, `Z ≈ fx·D / D_pixels` (o mesmo princípio do PnP, só que sem orientação).

### Faça
```bash
# Ajuste offline (rápido, sem ROS). Grave antes um vídeo do local de teste!
ros2 run base_landing_vision hsv_tuner --source 0          # P imprime o YAML

# Ou ao vivo no ROS, com sliders:
ros2 launch base_landing_vision zed.launch.py method:=color      # ou webcam.launch.py method:=color
ros2 run rqt_reconfigure rqt_reconfigure                         # mexa nos sliders
ros2 run rqt_image_view rqt_image_view /color_base_detector/mask
ros2 param dump /color_base_detector > ~/minha_cor.yaml          # salve o que funcionou
```

### Exercícios
13. **Robustez à luz.** Ajuste os limiares numa sala e teste em outra (ou
    perto da janela). Quanto o `v_min` precisa mudar? Isso é o risco 5.4 do
    relatório; documente com números.
14. **Forma como filtro.** Coloque objetos da mesma cor e formas diferentes na
    cena. Quais filtros (circularidade, solidez, vértices) eliminam os falsos positivos?
15. **Cor × ArUco.** Rode `method:=both` na ZED e compare a posição 3D dos dois
    métodos (`/color_base_detector/target_point` × `/aruco_detector/target_point_depth`).

---

## 8. Próximo método: rede neural (YOLO)

Os nós deste pacote já têm o "formato" de um detector de rede: imagem entra,
caixa/centroide sai, profundidade da ZED dá o Z. O roteiro sugerido:

1. **Dados.** Gravem a base em situações variadas com `ros2 bag record
   /zed/zed_node/rgb/color/rect/image` (altura, luz, fundo, inclinação).
   Extraiam quadros e anotem (CVAT, Label Studio ou Roboflow). Algumas centenas
   de imagens variadas já dão um primeiro modelo útil.
2. **Treino.** Façam *fine-tuning* de um modelo pequeno (YOLO11n) a partir dos
   pesos COCO. Separem um conjunto de **teste gravado em outro dia/local**: é ele
   que diz se o modelo generaliza.
3. **Nó.** Copiem a estrutura do `color_base_node.py`: troquem `ColorBaseDetector`
   por um módulo `core/yolo_detection.py` que devolva caixas; usem
   `robust_depth_in_polygon` com os cantos da caixa e `deproject` no centro.
4. **Na OAK.** Convertam o mesmo modelo para o formato da OAK e comparem latência
   e precisão **com o mesmo conjunto de teste**. Isso fecha a pergunta de
   pesquisa 1 do relatório.

O detector por cor é um bom "baseline" para a rede: se a YOLO não superar a cor
nos casos difíceis (luz ruim, fundo da mesma cor, base parcialmente ocluída), o
ganho não justifica o custo.

---

## 9. Problemas comuns

| Sintoma | Causa provável / solução |
|---|---|
| `Aguardando CameraInfo com calibração` | Sem `calibration_file`, ou tópico `camera_info` errado. `ros2 topic echo /webcam/camera_info --once` |
| Marcador aparece no debug mas sem eixos | Pose descartada: erro de reprojeção > `max_reproj_error_px` (calibração ruim, papel curvado, desfoque) |
| `z` sistematicamente errado em X% | `marker_length` errado (meça o quadrado preto!) ou calibração em outra resolução |
| Orientação "pisca" | Ambiguidade (Etapa 3). Use marcador maior ou incline a câmera |
| Nada chega no nó (ZED) | Nome do tópico: `ros2 topic list \| grep zed` e `topic_style:=old/new` |
| `Sem mapa de profundidade recente` | Tópico `depth` errado, ou relógios fora de sincronia (`depth_max_age_s`) |
| `ImportError` no `cv_bridge` / NumPy | OpenCV/NumPy do `pip` misturados com os do sistema |
| Webcam não abre no Docker | Faltou `--device=/dev/video0`; veja `v4l2-ctl --list-devices` |
| fps baixo na webcam | Use `fourcc` MJPG (padrão) e resolução menor |

---

## 10. Ordem sugerida de leitura do código

1. `core/pose.py`: o coração geométrico; leia junto com a Etapa 3.
2. `test/synthetic.py`: como **gerar** uma imagem a partir de uma pose (o inverso
   do PnP). Entender isso é entender a projeção.
3. `core/aruco_detection.py` → `aruco_node.py`: como o núcleo vira nó ROS.
4. `core/depth.py` → parte de profundidade do `aruco_node.py`.
5. `core/color_detection.py` → `color_base_node.py` (parâmetros dinâmicos).
6. `depth_eval_node.py`: serviço ROS + estatística.

Um bom exercício final: **escrevam um teste novo** em `test/test_core.py` (por
exemplo, ruído na imagem aumentando o desvio padrão de `z`) antes de mudar
qualquer coisa no núcleo.
