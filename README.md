# Efeito da detecção e do recorte facial na classificação de expressões em imagens não controladas

Trabalho final de Visão Computacional (CI1026, UFPR). Pipeline de detecção → alinhamento → classificação de
expressões: Haar e MTCNN como detectores e duas ResNet-18 (ImageNet) com fine-tuning a 112 px, uma no RAF-DB e outra
no FER2013, como classificadores. O relatório está em `relatorio_final.tex`.

## Objetivo
Medir como a detecção do rosto afeta a classificação da expressão.

- **Parte A (detecção):** quanto o Haar (Viola-Jones, OpenCV) e o MTCNN acertam no WIDER FACE (validação), pelo
  protocolo oficial (AP com IoU 0,5 nos subconjuntos Easy, Medium e Hard), e a que custo de tempo.
- **Parte B (pipeline completo):** no ExpW, um dataset de fotos inteiras com as expressões anotadas, cada
  classificador recebe o mesmo rosto recortado de quatro formas: a caixa anotada do dataset, a caixa do Haar, a caixa
  do MTCNN e o MTCNN alinhado pelos 5 keypoints no template do classificador. Medimos como o F1 muda de um recorte
  para outro e comparamos os dois classificadores nos mesmos rostos. A amostra tem 2.800 rostos (400 por classe,
  confiança de anotação ≥ 60).

## Principais resultados
- **Detecção:** o MTCNN teve AP de 0,779 no Easy do WIDER FACE, contra 0,429 do Haar, e achou 98,4% dos rostos do
  ExpW, contra 86,8% do Haar. É cerca de 2 vezes mais lento.
- **Recorte:** o tipo de recorte mudou o F1 macro em até 11 pontos. O melhor recorte foi o que reproduz a geometria do
  treino de cada classificador: a caixa justa do MTCNN para o RAF-DB (F1 0,452) e o MTCNN alinhado para o FER2013
  (F1 0,449).
- **Classificadores:** com o melhor recorte de cada um, os dois empatam. Com o mesmo recorte para os dois, o
  vencedor muda conforme o detector.
- **Troca de dataset:** mesmo com o melhor recorte, o F1 no ExpW (~0,45) fica bem abaixo do F1 de validação de cada
  classificador (0,748 no RAF-DB e 0,669 no FER2013).

## Dados (todos públicos, sem pedido de acesso)
Todos são baixados pelos próprios scripts.

| Dataset | Uso | Tamanho baixado |
|---|---|---|
| WIDER FACE, validação (Hugging Face `CUHK-CSE/wider_face`) + `eval_tools` oficiais | Parte A (3.226 imagens) | ~370 MB |
| RAF-DB (Kaggle `shuvoalok/raf-db-dataset`) e FER2013 (Kaggle `msambare/fer2013`) | treino dos classificadores (10% do treino como validação; o teste oficial nunca é lido) e template de alinhamento | ~60 MB e ~140 MB |
| ExpW (Kaggle `mohammedaaltaha/expwds`, só as imagens da amostra) | Parte B (2.800 rostos) | ~110 MB (de 8,1 GB) |

## Como rodar
Ambiente: Linux, Python 3.13 e `pip install -r requirements.txt`. O treino usa GPU (testado numa GTX 1060 3GB); a
detecção roda na CPU.

```bash
./run_all.sh > logs/run_all.log 2>&1   # retomável: se parar, rode de novo
```

O `run_all.sh` usa `systemd-run` para limitar a memória do MTCNN no WIDER, porque a reimplementação em TensorFlow
acumula memória entre imagens de tamanhos diferentes. Os pesos dos classificadores já estão em `models/`, então o
treino é pulado; para retreinar, apague-os. As etapas:

| Script | O que faz | Saída |
|---|---|---|
| `src/download_wider.py` | baixa o WIDER val, o `eval_tools` e o port Python da avaliação | `data/wider/` |
| `src/detect_wider.py haar\|mtcnn\|mtcnn_artigo` | detecção no WIDER val, no formato oficial (`mtcnn_artigo` = MTCNN com limiar 0,7 na O-Net, como no código original) | `outputs/wider_preds/` |
| `src/eval_wider.py` | AP Easy/Medium/Hard e curvas PR (port Python do código oficial) | `outputs/wider_ap.csv` |
| `src/train_classifier.py rafdb\|fer2013` | fine-tuning da ResNet-18 (~7 e ~16 min) | `models/` |
| `src/verify_checkpoints.py` | reavalia os pesos de `models/` na validação | `outputs/checkpoint_check.csv` |
| `src/sample_expw.py` | sorteia a amostra do ExpW e baixa as imagens | `outputs/expw_sample.csv` |
| `src/detect_expw.py` | Haar e MTCNN nas fotos do ExpW; MTCNN nos recortes de validação do RAF-DB e do FER2013 (para o template) | `outputs/detections/` |
| `src/classify_expw.py` | templates, recortes, classificação, métricas e exemplos | `outputs/expw_metrics.csv` |

Depois do pipeline, gere o notebook com as análises e as figuras do relatório (salvas em `figures/`):
```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

O relatório usa o template da SBC (`sbc-template.sty`) e as figuras de `figures/`, que não estão no repositório e são
geradas pelo notebook.

## Estrutura
```
src/            scripts do pipeline (detectores em detectors.py, classificadores em fer_models.py)
models/         pesos das duas ResNet-18
outputs/        resultados: AP, detecções, predições, métricas e templates
main.ipynb      análises e figuras (gerado por build_notebook.py)
run_all.sh      pipeline completo
```

## Baselines publicados (WIDER FACE)
Calculados a partir das curvas PR distribuídas no `eval_tools` oficial (`plot/baselines`), com o mesmo VOC AP:

| Método | Easy | Medium | Hard | Conjunto |
|---|---|---|---|---|
| VJ (Viola-Jones) | 0,413 | 0,333 | 0,137 | teste, cenário "Ext" (detector usado como veio) |
| MTCNN | 0,851 | 0,820 | 0,608 | teste, cenário "Int" (treinado no treino do WIDER) |

Nós avaliamos na validação (o gabarito do teste não é público). A validação e o teste foram sorteados da mesma
forma (40/10/50 por categoria de evento), então a comparação é razoável, mas não idêntica.
