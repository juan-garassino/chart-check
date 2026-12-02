"""Writes chart_check_gpu.ipynb: the team notebook's style (numbered steps, Spanish comments, dual output binary +
issues, checkpoints, models saved to the bucket) with CNN / EfficientNetB0 / SigLIP, every track and recipe of the
slides, read from the bucket's arrow/ datasets, and a comparison table over every saved run.

    python3 notebooks/make_gpu_notebook.py   → notebooks/chart_check_gpu.ipynb
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

CELLS = []


def md(src):
    CELLS.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src.strip("\n")})


def code(src):
    CELLS.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "outputs": [], "execution_count": None,
                  "source": src.strip("\n")})


md("""
# Chart Check en GPU: todos los experimentos de las slides

Mismo estilo que `Untitled.ipynb`: salida doble (`binary` + `issues`), checkpoints, modelo y métricas guardados en el bucket.
Datos: `data-chart-check/arrow/` (real + sintético, splits listos, imágenes ya preparadas a 448 px).

**Un experimento por corrida**: se elige en la celda de configuración (`MODEL`, `TRACK`, `RECIPE`, `SYNTH_PER_REAL`, `SEED`),
*Run All*, y queda guardado en `models/<nombre>/`: pesos, `history.csv`, `test_metrics.json`, `test_predictions.csv`.
La última celda compara todas las corridas guardadas.

| `MODEL` | GPU | tiempo aprox. (L4), receta `real` |
|---|---|---|
| `"cnn"` (desde cero) | cualquiera | ~3 min |
| `"efficientnet"` | cualquiera con TensorFlow (L4, T4, A100) | ~5 min |
| `"siglip"` | 24 GB (L4 o A100) | ~25 min |

| `TRACK` | entrenamiento | test |
|---|---|---|
| `"track1"` | 526 reales (el split del paper) | 2,073 |
| `"track2"` | 2,077 reales | 522 |
| `"curve1026"`, `"curve1526"` | 526 + 500 / + 1,000 reales | los mismos 510 (`curve_test`) |
| `"curve2077"` | 2,077 reales | los mismos 510 |

| `RECIPE` | qué |
|---|---|
| `"real"` | solo charts reales |
| `"synth_only"` | solo los 11,997 sintéticos (el protocolo del paper), test en reales |
| `"synth_then_real"` | primero sintéticos, después reales |
| `"mix"` | reales + sintéticos en el mismo entrenamiento: `SYNTH_PER_REAL` sintéticos por cada real (0.25, 1, 4, 10…) |

Referencia (track 1, test): CNN ≈ 34% caught · 49% Hit@2; EfficientNetB0 ≈ 65% · 73%; SigLIP ≈ 89% · 82%.
""")

md("""
## 0. Preparar la máquina
El bucket `charts_project` se monta como una carpeta (`~/charts_project`) con **gcsfuse**: los notebooks leen y escriben ahí como en un disco.
Si ya está montado (por otro notebook), no se vuelve a montar. `keras-hub` trae los modelos preentrenados (EfficientNet, SigLIP).
""")

code("""
# 0. Montar el bucket (como en Untitled.ipynb) e instalar lo que falta
!mkdir -p ~/charts_project
!mountpoint -q ~/charts_project || gcsfuse --implicit-dirs charts_project ~/charts_project
!pip install -q keras-hub==0.33.0 datasets
""")

md("""
## Configuración: el experimento
**Es la única celda que hay que tocar.** Cada combinación es un experimento distinto y se guarda en su propia carpeta (`RUN_NAME`), así nunca se pisan.
- `MODEL`: qué red. `cnn` aprende desde cero; `efficientnet` y `siglip` parten de pesos preentrenados (transfer learning).
- `TRACK`: qué charts reales se usan para entrenar y para el test (ver la tabla de arriba).
- `RECIPE`: si se usan los sintéticos y cómo.
- `SYNTH_PER_REAL`: en `mix`, cuántos sintéticos por cada chart real (0.25 = uno cada cuatro reales; 4 = cuatro por cada real).
- `SEED`: la semilla. Dos seeds del mismo experimento muestran cuánto cambia el resultado solo por azar.
- `SMOKE`: prueba rápida del código (16 imágenes, 1 época). Los números de un SMOKE no significan nada.

`SETTINGS` es la receta de cada modelo (tamaño de imagen, batch, épocas, learning rate) con la que se obtuvieron los resultados de las slides.
""")

code("""
import json
import time
from pathlib import Path

import keras
import keras_hub
import numpy as np
import pandas as pd
import tensorflow as tf
from datasets import Image as HFImage
from datasets import concatenate_datasets, load_from_disk
from sklearn.metrics import average_precision_score

# Configuración: lo único que hay que cambiar
MODEL = "efficientnet"     # "cnn", "efficientnet" o "siglip"
TRACK = "track1"           # "track1", "track2", "curve1026", "curve1526", "curve2077"
RECIPE = "real"            # "real", "synth_only", "synth_then_real", "mix"
SYNTH_PER_REAL = 0.25      # solo para RECIPE = "mix": sintéticos por cada chart real (0.25, 1, 4, 10…)
SEED = 42
SMOKE = False              # True: pocas imágenes y 1 época, solo para probar el código

keras.utils.set_random_seed(SEED)
ROOT = Path.home() / "charts_project" / "data-chart-check"
ARROW = ROOT / "arrow"

ISSUE_LABELS = [
    "3d",
    "discretized continuous variable",
    "dual axis",
    "inappropriate axis range",
    "inappropriate item order",
    "inappropriate use of line chart",
    "inappropriate use of pie chart",
    "inconsistent binning size",
    "inconsistent tick intervals",
    "inverted axis",
    "misrepresentation",
    "truncated axis",
]

SETTINGS = {  # la receta de los resultados de referencia (pre_* = fase sintética)
    "cnn": dict(preset=None, size=224, batch=32, epochs=25, lr=1e-3, pre_epochs=8, pre_lr=1e-3),
    "efficientnet": dict(preset="efficientnet_b0_ra_imagenet", size=224, batch=32, epochs=8, lr=1e-4, pre_epochs=3, pre_lr=3e-4),
    "siglip": dict(preset="siglip_so400m_patch14_384", size=384, batch=8, epochs=4, lr=5e-5, pre_epochs=2, pre_lr=5e-5),
}[MODEL]
SIZE = SETTINGS["size"]
RUN_NAME = f"{MODEL}_{TRACK}_{RECIPE}" + (f"{SYNTH_PER_REAL:g}" if RECIPE == "mix" else "") + f"_s{SEED}"

gpus = tf.config.list_physical_devices("GPU")
print("GPU:", gpus or "NINGUNA (en CPU solo sirve SMOKE = True)")
print("Experimento:", RUN_NAME)
if MODEL == "siglip" and gpus:
  keras.mixed_precision.set_global_policy("mixed_bfloat16")  # SigLIP (400M parámetros) cabe en 24 GB y va ~2x más rápido
""")

md("""
## 1. Los datos
`arrow/real` ya trae todos los splits: no hay que dividir nada a mano, y todos los equipos usan exactamente los mismos charts.
- **Test**: solo para el resultado final. Nunca se elige nada (épocas, modelo, umbral) mirándolo.
- **Validación**: el fold 0 de los charts de *entrenamiento* (no del test). Sirve para el checkpoint y el early stopping.
  Los folds respetan los grupos de casi-duplicados: un chart y su copia nunca quedan uno en train y otro en validación.
- **Sintéticos**: los 11,997 de entrenamiento (`synth_13855/train`) y 1,858 de validación (`synth_13855/val`).
""")

code("""
# 1. Cargar los datos (arrow: splits listos)
real = load_from_disk(str(ARROW / "real"))
synth = load_from_disk(str(ARROW / "synth_13855"))   # train: 11,997 · val: 1,858

if TRACK.startswith("curve"):
  train_all = real["track2_train"] if TRACK == "curve2077" else real[f"curve_train_{TRACK[5:]}"]
  test_real = real["curve_test"]                     # los mismos 510 charts para cada punto de la curva
else:
  train_all, test_real = real[f"{TRACK}_train"], real[f"{TRACK}_test"]

# Validación: el fold 0 de los charts de entrenamiento (nunca el test)
fold = "t1_fold" if TRACK == "track1" else "t2_fold"
val_real = train_all.filter(lambda f: f == 0, input_columns=fold)
train_real = train_all.filter(lambda f: f != 0, input_columns=fold)
synth_train, synth_val = synth["train"], synth["val"]

if SMOKE:
  pick = lambda d, n: d.shuffle(seed=SEED).select(range(min(n, len(d))))  # muestra al azar: con charts limpios y engañosos
  train_real, val_real, test_real = pick(train_real, 32), pick(val_real, 16), pick(test_real, 64)
  synth_train, synth_val = pick(synth_train, 32), pick(synth_val, 16)

print(f"Train real: {len(train_real)} | Val real: {len(val_real)} | Test real: {len(test_real)} | Sintéticos: {len(synth_train)}")
""")

md("""
## 2. Preprocesamiento y targets
- **X**: la imagen sola. Ya viene preparada en el arrow (fondo blanco, cuadrada, 448 px): aquí solo se lleva al tamaño del modelo (224 o 384).
- **y**: dos salidas, como en `Untitled.ipynb`. `binary` = ¿el chart es engañoso? (1 número); `issues` = cuál de los 12 problemas tiene (12 números, puede tener varios).
- `.cache()`: cada imagen se decodifica una sola vez; las épocas siguientes la leen de memoria (mucho más rápido).
- **Aumento de realismo, solo en sintéticos**: los sintéticos son "demasiado limpios" (los modelos los distinguen de los reales con AUC 1.00).
  Se les agrega compresión JPEG, cambios de brillo/contraste y un poco de blur. Nunca se dan vuelta (flip): un eje invertido *es* un problema.
- `mix`: los reales y una muestra de sintéticos se mezclan en un solo dataset; cada imagen lleva una marca (`is_synth`) para saber a cuáles aplicar el aumento.
""")

code("""
# 2. Preprocesamiento y targets duales
def encode_targets(labels):
  label_set = set(labels or [])
  y_bin = np.float32(len(label_set) > 0)
  y_issues = np.array([lbl in label_set for lbl in ISSUE_LABELS], dtype=np.float32)
  return y_bin, y_issues


def realism(x):
  # Los sintéticos se ven demasiado limpios: compresión, brillo, contraste, un poco de blur. Nunca flips (un eje invertido es un error)
  x = tf.cast(tf.image.random_jpeg_quality(tf.cast(x, tf.uint8), 30, 95), tf.float32)
  x = tf.image.random_contrast(tf.image.random_brightness(x, 20.0), 0.8, 1.2)
  small = tf.cast(SIZE * tf.random.uniform([], 0.6, 1.0), tf.int32)
  return tf.clip_by_value(tf.image.resize(tf.image.resize(x, (small, small)), (SIZE, SIZE)), 0, 255)


def make_pipeline(hf_dataset, training=False, is_synth=None):
  # is_synth: un 0/1 por chart; el aumento de realismo se aplica solo a los sintéticos
  raw = hf_dataset.cast_column("image", HFImage(decode=False))  # bytes JPEG: TensorFlow los decodifica en paralelo
  images = [r["bytes"] for r in raw["image"]]
  y_bin, y_issues = map(np.array, zip(*[encode_targets(m) for m in raw["misleader"]]))
  flags = np.zeros(len(images), bool) if is_synth is None else np.asarray(is_synth, bool)
  ds = tf.data.Dataset.from_tensor_slices((images, flags, {"binary": y_bin[:, None], "issues": y_issues}))
  ds = ds.map(lambda b, s, y: (tf.image.resize(tf.io.decode_jpeg(b, channels=3), (SIZE, SIZE)), s, y),
              num_parallel_calls=tf.data.AUTOTUNE).cache()  # cada imagen se prepara una sola vez
  if training:
    ds = ds.shuffle(min(len(images), 8192), seed=SEED)
  ds = ds.map(lambda x, s, y: (tf.cond(s, lambda: realism(x), lambda: x), y), num_parallel_calls=tf.data.AUTOTUNE)
  return ds.batch(SETTINGS["batch"]).prefetch(tf.data.AUTOTUNE)


keep = ["image", "misleader"]
if RECIPE == "mix":  # reales + una muestra de sintéticos en el mismo entrenamiento
  n_synth = min(len(synth_train), round(SYNTH_PER_REAL * len(train_real)))
  extra = synth_train.shuffle(seed=SEED).select(range(n_synth))
  train_mix = concatenate_datasets([train_real.select_columns(keep), extra.select_columns(keep)])
  train_ds = make_pipeline(train_mix, training=True, is_synth=[0] * len(train_real) + [1] * n_synth)
  print(f"Mix: {len(train_real)} reales + {n_synth} sintéticos ({SYNTH_PER_REAL:g} por real)")
elif RECIPE == "synth_only":  # el protocolo del paper: ningún chart real para entrenar ni validar
  train_ds = make_pipeline(synth_train, training=True, is_synth=[1] * len(synth_train))
else:
  train_ds = make_pipeline(train_real, training=True)
val_ds = make_pipeline(synth_val) if RECIPE == "synth_only" else make_pipeline(val_real)
test_ds = make_pipeline(test_real)
synth_ds = make_pipeline(synth_train, training=True, is_synth=[1] * len(synth_train)) if RECIPE == "synth_then_real" else None
""")

md("""
## 3. El modelo
Todas las redes terminan igual: un vector por imagen → `Dropout` → dos capas `Dense` con sigmoide (`binary` y `issues`).
- **CNN desde cero**: 4 bloques de convoluciones con pesos al azar. Es la base: lo que se aprende solo con estos charts.
- **EfficientNetB0**: preentrenada en ImageNet (fotos). Se re-entrena entera con un learning rate bajo.
- **SigLIP so400m**: preentrenada con millones de pares imagen–texto de la web (entiende gráficos y texto en imágenes). Tiene 400M de parámetros:
  se congelan los primeros bloques y se entrenan solo los **últimos 6** (si no, no cabe en una GPU de 24 GB).
- `ImageConverter`: cada modelo preentrenado espera los píxeles en su propia escala; el converter la aplica solo.
- `AdamW` con `weight_decay`: Adam con una pequeña penalización a pesos grandes (evita sobreajuste).
""")

code("""
# 3. Modelo dual (CNN desde cero, o backbone preentrenado de keras-hub) + dos salidas
def build_model():
  inputs = keras.Input((SIZE, SIZE, 3), name="image")
  if MODEL == "cnn":  # una CNN pequeña con pesos al azar
    x = keras.layers.Rescaling(1 / 255.0)(inputs)
    for filters in (32, 64, 128, 256):
      for _ in range(2):
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.Activation("relu")(keras.layers.BatchNormalization()(x))
      x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
  else:
    converter = keras_hub.layers.ImageConverter.from_preset(SETTINGS["preset"])  # escala los píxeles como espera cada modelo
    backbone = keras_hub.models.Backbone.from_preset(SETTINGS["preset"])
    if MODEL == "siglip":
      encoder = backbone.vision_encoder  # solo la torre de imagen
      block = lambda l: int(l.name.rsplit("_", 1)[-1]) if "encoder_block_" in l.name and l.name.rsplit("_", 1)[-1].isdigit() else None
      blocks = sorted({b for l in encoder._flatten_layers() if (b := block(l)) is not None})
      for layer in encoder._flatten_layers(include_self=False):  # entrenar solo los últimos 6 bloques: cabe en 24 GB
        if block(layer) is not None:
          layer.trainable = block(layer) in blocks[-6:]
        elif "embedding" in layer.name:
          layer.trainable = False
      x = encoder(converter(inputs))
      if len(x.shape) == 3:  # si devuelve un vector por "token" (parche de imagen): la media de todos
        x = keras.ops.mean(x, axis=1)
    else:
      x = keras.layers.GlobalAveragePooling2D(name="gap")(backbone(converter(inputs)))
  shared = keras.layers.Dropout(0.3, name="head_dropout")(x)
  out_binary = keras.layers.Dense(1, activation="sigmoid", name="binary", dtype="float32")(shared)
  out_issues = keras.layers.Dense(len(ISSUE_LABELS), activation="sigmoid", name="issues", dtype="float32")(shared)
  return keras.Model(inputs, {"binary": out_binary, "issues": out_issues}, name=RUN_NAME)


def compile_model(model, lr):
  model.compile(
      optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
      loss={"binary": "binary_crossentropy", "issues": "binary_crossentropy"},
      metrics={"binary": [keras.metrics.AUC(name="auc")], "issues": [keras.metrics.AUC(name="auc", multi_label=True)]},
  )


model = build_model()
print(model.name, f"| parámetros entrenables: {sum(np.prod(w.shape) for w in model.trainable_weights):,}")
""")

md("""
## 4. Fase sintética (solo `synth_then_real`)
Primero el modelo aprende los 12 problemas con los 11,997 sintéticos (muchos ejemplos, etiquetas perfectas), y después sigue entrenando con los reales (paso 5).
En las slides esto ayudó a **nombrar** el problema (Hit@2 +3 a +5 puntos) pero no a **detectar** más charts engañosos.
""")

code("""
# 4. (Solo synth_then_real) Fase sintética: primero los 11,997 sintéticos, después los reales
if RECIPE == "synth_then_real":
  compile_model(model, SETTINGS["pre_lr"])
  model.fit(synth_ds, epochs=1 if SMOKE else SETTINGS["pre_epochs"])
""")

md("""
## 5. Entrenamiento
Los mismos callbacks que `Untitled.ipynb`:
- `ModelCheckpoint`: guarda los pesos de la mejor época (menor `val_loss`).
- `EarlyStopping`: corta si la validación no mejora en 3 épocas y vuelve a los mejores pesos.
- `CSVLogger`: la curva de entrenamiento en `history.csv`.

En `synth_only` se entrena y valida solo con sintéticos (el protocolo del paper): ningún chart real se usa hasta el test.
""")

code("""
# 5. Entrenamiento (reales, sintéticos o mezcla según RECIPE)
RUN_DIR = ROOT / "models" / RUN_NAME
RUN_DIR.mkdir(parents=True, exist_ok=True)
compile_model(model, SETTINGS["pre_lr"] if RECIPE == "synth_only" else SETTINGS["lr"])

callbacks = [
    keras.callbacks.ModelCheckpoint(str(RUN_DIR / "best.weights.h5"), monitor="val_loss", save_best_only=True,
                                    save_weights_only=True, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    keras.callbacks.CSVLogger(str(RUN_DIR / "history.csv")),
]
epochs = SETTINGS["pre_epochs"] if RECIPE == "synth_only" else SETTINGS["epochs"]
t0 = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=1 if SMOKE else epochs, callbacks=callbacks)
print(f"Entrenamiento: {(time.time() - t0) / 60:.1f} min")
""")

md("""
## 6. Evaluación en test: las métricas del proyecto
- **caught al 10% de falsas alarmas**: se elige el umbral que avisa en 1 de cada 10 charts *limpios*; ¿qué % de los charts *engañosos* quedan por encima? (lo que importa a un usuario).
- **Hit@2**: en los charts engañosos, ¿alguno de los 2 problemas con mayor puntaje es correcto? (el dummy ya saca ~63%).
- **PR-AUC por problema**: qué tan bien se ordena cada problema por separado (0 = mal, 1 = perfecto; el azar es la proporción de charts con ese problema).

Se guardan los pesos, las métricas (`test_metrics.json`) y **las predicciones de cada chart de test** (`test_predictions.csv`), para comparar o promediar modelos sin volver a entrenar.
""")

code("""
# 6. Evaluación en test (las métricas del proyecto) y guardar modelo, métricas y predicciones
def score(y_bin, Y, p_bin, p_iss):
  threshold = np.quantile(p_bin[~y_bin], 0.90)        # avisa en 1 de cada 10 charts limpios
  caught = float((p_bin[y_bin] > threshold).mean())   # % de charts engañosos detectados
  top2 = np.argsort(-p_iss, axis=1)[:, :2]
  hit2 = float(np.mean([Y[i, top2[i]].any() for i in np.flatnonzero(y_bin)]))  # uno de los 2 problemas nombrados es correcto
  return caught, hit2


pred = model.predict(test_ds, verbose=0)
p_bin, p_iss = pred["binary"].ravel(), pred["issues"]
y = [encode_targets(m) for m in test_real["misleader"]]
y_bin = np.array([b for b, _ in y]) > 0
Y = np.array([i for _, i in y]) > 0
caught, hit2 = score(y_bin, Y, p_bin, p_iss)
pr_auc = {lbl: float(average_precision_score(Y[:, j], p_iss[:, j])) for j, lbl in enumerate(ISSUE_LABELS) if Y[:, j].any()}

metrics = {"run": RUN_NAME, "model": MODEL, "track": TRACK, "recipe": RECIPE, "synth_per_real": SYNTH_PER_REAL if RECIPE == "mix" else None,
           "seed": SEED, "test_charts": int(len(y_bin)), "caught_at_10pct_false_warnings": caught, "hit_at_2": hit2,
           "pr_auc_per_issue": pr_auc}
print(f"{RUN_NAME}: caught {100 * caught:.1f}% · Hit@2 {100 * hit2:.1f}% ({len(y_bin)} charts de test)")
for lbl, v in sorted(pr_auc.items(), key=lambda kv: -kv[1]):
  print(f"  PR-AUC {lbl:35s} {v:.2f}")

model.save_weights(str(RUN_DIR / "final.weights.h5"))  # pesos (SigLIP: ~1.7 GB)
(RUN_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# Predicciones por chart de test: para comparar modelos chart a chart o promediarlos sin reentrenar
preds = pd.DataFrame({"key": test_real["key"], "misleading": y_bin.astype(int), "p_binary": p_bin})
for j, lbl in enumerate(ISSUE_LABELS):
  preds[f"true {lbl}"], preds[f"p {lbl}"] = Y[:, j].astype(int), p_iss[:, j]
preds.to_csv(RUN_DIR / "test_predictions.csv", index=False)
print("Guardado en", RUN_DIR)
""")

md("""
## 7. Comparación de todas las corridas
Lee todas las carpetas de `models/` creadas por este notebook y arma una tabla. **Solo se comparan corridas con el mismo test** (mismo `track`): distinto test = distintos charts.
Para saber si una diferencia es real y no azar, conviene correr 2 seeds de cada experimento.

`average_runs([...])` promedia las predicciones de varias corridas del mismo test: promediar redes entrenadas distinto suele sumar varios puntos
(en las slides, 4 SigLIP promediados llegaron a 94% caught).
""")

code("""
# 7. Comparación: todas las corridas guardadas en models/, agrupadas por test (mismos charts = comparables)
rows = []
for f in sorted((ROOT / "models").glob("*/test_metrics.json")):
  m = json.loads(f.read_text())
  if "run" in m:  # solo las corridas de este notebook
    rows.append({k: m[k] for k in ("track", "model", "recipe", "synth_per_real", "seed", "test_charts")} |
                {"caught %": round(100 * m["caught_at_10pct_false_warnings"], 1), "Hit@2 %": round(100 * m["hit_at_2"], 1)})
table = pd.DataFrame(rows)
if len(table):
  print(table.sort_values(["track", "caught %"], ascending=[True, False]).to_string(index=False))

# Promedio de varias corridas del mismo test (p. ej. 2 seeds, o real + synth_then_real): suele ganar varios puntos
def average_runs(names):
  P = [pd.read_csv(ROOT / "models" / n / "test_predictions.csv").sort_values("key").reset_index(drop=True) for n in names]
  assert all((p.key.values == P[0].key.values).all() for p in P), "las corridas deben tener el mismo test"
  p_bin = np.mean([p.p_binary.values for p in P], axis=0)
  p_iss = np.mean([p[[f"p {l}" for l in ISSUE_LABELS]].values for p in P], axis=0)
  caught, hit2 = score(P[0].misleading.values > 0, P[0][[f"true {l}" for l in ISSUE_LABELS]].values > 0, p_bin, p_iss)
  print(f"Promedio de {len(names)} corridas: caught {100 * caught:.1f}% · Hit@2 {100 * hit2:.1f}%")

# Ejemplo: average_runs(["siglip_track1_real_s42", "siglip_track1_real_s7"])
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("chart_check_gpu.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(out, len(CELLS), "cells")
