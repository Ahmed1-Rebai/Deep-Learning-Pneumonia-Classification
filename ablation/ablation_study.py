"""Étude d'ablation : on retire UNE technique à la fois et on mesure l'effet.

Même protocole que le notebook : mêmes images, même découpage 80/20 (random_state=42),
mêmes modèles, mêmes callbacks, batch 32. Chaque variante est entraînée avec 3 graines
(initialisation, ordre des lots, augmentation). Résultats : ablation/results.jsonl

Seule différence avec le notebook : les images 224x224 sont gardées en mémoire et
l'augmentation (mêmes amplitudes) est faite par tf.data, pour aller plus vite.
Usage : python ablation/ablation_study.py
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
nb = json.load(open("Projet_CNN_Pneumonia_Classification.ipynb"))
exec("".join(nb["cells"][2]["source"]))          # imports, GPU, SEED, hyperparamètres du notebook
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

OUT = ROOT / "ablation" / "results.jsonl"
SEEDS = [42, 7, 2024]

# ---------- Données (identiques au notebook) ----------
def build_dataframe(d):
    rec = [dict(filepath=str(p), label=l) for l in CLASS_NAMES for p in sorted((d / l).iterdir())
           if p.suffix.lower() in {".jpeg", ".jpg", ".png"}]
    return pd.DataFrame(rec, columns=["filepath", "label"])

D = Path("chest_xray")
tr_df, va_df = train_test_split(build_dataframe(D / "train"), test_size=0.20,
                                stratify=build_dataframe(D / "train")["label"], random_state=42)
te_df = build_dataframe(D / "test")

def load(df):
    def one(f):
        return np.asarray(Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST), np.uint8)
    with ThreadPoolExecutor(12) as ex:
        X = np.stack(list(ex.map(one, df["filepath"])))
    return X, (df["label"] == "PNEUMONIA").to_numpy().astype("float32")

t0 = time.time()
with tf.device("/CPU:0"):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load(tr_df), load(va_df), load(te_df)
print("chargement", Xtr.shape, Xva.shape, Xte.shape, f"{time.time()-t0:.0f}s", flush=True)
w = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
CW = {i: float(v) for i, v in enumerate(w)}
print("class_weight", CW, flush=True)

def affine(imgs):
    """Rotation ±15°, zoom ±15 % (x et y indépendants), translation ±10 %, bord le plus proche."""
    n = tf.shape(imgs)[0]; s = float(IMG_SIZE)
    th = tf.random.uniform([n], -15., 15.) * np.pi / 180.
    zx = tf.random.uniform([n], .85, 1.15); zy = tf.random.uniform([n], .85, 1.15)
    tx = tf.random.uniform([n], -.1, .1) * s; ty = tf.random.uniform([n], -.1, .1) * s
    c, si = tf.cos(th), tf.sin(th); o = (s - 1) / 2
    a0, a1, b0, b1 = c * zx, -si * zy, si * zx, c * zy
    a2 = o - a0 * o - a1 * o + tx; b2 = o - b0 * o - b1 * o + ty
    z = tf.zeros([n]); T = tf.stack([a0, a1, a2, b0, b1, b2, z, z], 1)
    return tf.raw_ops.ImageProjectiveTransformV3(images=imgs, transforms=T, output_shape=[IMG_SIZE, IMG_SIZE],
              fill_value=0., interpolation="BILINEAR", fill_mode="NEAREST")

def make_ds(X, y, train=False, aug=False, seed=0):
    idx = tf.data.Dataset.range(len(X))
    if train: idx = idx.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    def get(i):
        x, l = tf.numpy_function(lambda k: (X[k], y[k]), [i], [tf.uint8, tf.float32])
        x.set_shape([None, IMG_SIZE, IMG_SIZE, 3]); l.set_shape([None])
        x = tf.cast(x, tf.float32) / 255.
        return (affine(x) if aug else x), l
    return idx.batch(BATCH_SIZE).map(get, num_parallel_calls=8).prefetch(4)

# ---------- Modèles (mêmes couches que le notebook, avec interrupteurs) ----------
def build_cnn(bn=True, drop=True, flatten=False):
    L = layers; inp = keras.Input((IMG_SIZE, IMG_SIZE, 3)); x = inp
    for f, d in ((32, 0), (64, .2), (128, .2), (256, 0)):
        x = L.Conv2D(f, 3, padding="same", activation="relu")(x)
        if bn: x = L.BatchNormalization()(x)
        x = L.MaxPooling2D(2)(x)
        if drop and d: x = L.Dropout(d)(x)
    x = L.Flatten()(x) if flatten else L.GlobalAveragePooling2D()(x)
    x = L.Dense(128, activation="relu")(x)
    if drop: x = L.Dropout(.5)(x)
    return keras.Model(inp, L.Dense(1, activation="sigmoid")(x))

def build_tl(weights="imagenet", drop=True):
    L = layers; inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), weights=weights, include_top=False,
                       input_tensor=L.Rescaling(2., offset=-1.)(inp))
    base.trainable = weights is None
    x = L.BatchNormalization()(L.GlobalAveragePooling2D()(base.output))
    if drop: x = L.Dropout(.3)(x)
    x = L.Dense(128, activation="relu")(x)
    if drop: x = L.Dropout(.2)(x)
    return keras.Model(inp, L.Dense(1, activation="sigmoid")(x)), base

def compile_(m, lr):
    m.compile(keras.optimizers.Adam(lr), "binary_crossentropy", metrics=["accuracy"])

def cbs(reduce_lr=True):
    c = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    if reduce_lr: c.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2, min_lr=1e-6))
    return c

def scores(m):
    out = {}
    for n, X, y in (("val", Xva, yva), ("test", Xte, yte)):
        p = m.predict(make_ds(X, y), verbose=0).ravel()
        tn, fp, fn, tp = confusion_matrix(y, (p >= .5).astype(int)).ravel()
        out[n] = dict(acc=float((tp + tn) / len(y)), sens=float(tp / (tp + fn)), spec=float(tn / (tn + fp)),
                      auc=float(roc_auc_score(y, p)), fp=int(fp), fn=int(fn))
    return out

def fit(m, ep, cw, aug, seed, reduce_lr=True):
    return m.fit(make_ds(Xtr, ytr, True, aug, seed), validation_data=make_ds(Xva, yva), epochs=ep,
                 class_weight=CW if cw else None, callbacks=cbs(reduce_lr), verbose=0).history

def save(model, variant, seed, m, hist, t):
    r = dict(model=model, variant=variant, seed=seed, params=m.count_params(), time=round(t, 1),
             epochs=len(hist["loss"]), best_val_loss=float(min(hist["val_loss"])),
             max_val_loss=float(max(hist["val_loss"])), hist={k: [float(x) for x in v] for k, v in hist.items()}, **scores(m))
    open(OUT, "a").write(json.dumps(r) + "\n")
    print(f"{model:4s} {variant:22s} seed={seed:<5d} ep={r['epochs']:2d} {t:5.0f}s vloss={r['best_val_loss']:.3f} "
          f"(max {r['max_val_loss']:.2f}) val={r['val']['acc']:.3f} test acc={r['test']['acc']:.3f} "
          f"sens={r['test']['sens']:.3f} spec={r['test']['spec']:.3f} auc={r['test']['auc']:.4f}", flush=True)

CNN = {"complet": {}, "sans BatchNorm": dict(bn=False), "sans Dropout": dict(drop=False),
       "Flatten (sans GAP)": dict(flatten=True), "sans augmentation": dict(aug=False),
       "sans class_weight": dict(cw=False), "sans ReduceLR": dict(reduce_lr=False)}
TL = {"complet": {}, "sans ImageNet": dict(weights=None), "BN dégelées": dict(unfreeze_bn=True),
      "fine-tuning lr 1e-3": dict(ft_lr=1e-3), "sans Dropout": dict(drop=False),
      "sans augmentation": dict(aug=False), "sans class_weight": dict(cw=False)}

done = set()
if OUT.exists():
    done = {(r["model"], r["variant"], r["seed"]) for r in map(json.loads, open(OUT))}

for seed in SEEDS:
    for v, o in CNN.items():
        if ("cnn", v, seed) in done: continue
        keras.backend.clear_session(); keras.utils.set_random_seed(seed); t = time.time()
        m = build_cnn(o.get("bn", True), o.get("drop", True), o.get("flatten", False)); compile_(m, 1e-3)
        h = fit(m, 15, o.get("cw", True), o.get("aug", True), seed, o.get("reduce_lr", True))
        save("cnn", v, seed, m, h, time.time() - t)
    for v, o in TL.items():
        if ("tl", v, seed) in done: continue
        keras.backend.clear_session(); keras.utils.set_random_seed(seed); t = time.time()
        cw, aug = o.get("cw", True), o.get("aug", True)
        m, base = build_tl(o.get("weights", "imagenet"), o.get("drop", True)); compile_(m, 1e-3)
        if v == "sans ImageNet":                        # mêmes couches, poids aléatoires, tout entraînable
            h = fit(m, 15, cw, aug, seed); save("tl", v, seed, m, h, time.time() - t); continue
        h = fit(m, 8, cw, aug, seed)
        if v == "complet": save("tl", "sans fine-tuning", seed, m, h, time.time() - t)
        base.trainable = True
        for l in base.layers[:-30]: l.trainable = False
        for l in base.layers[-30:]:
            if isinstance(l, layers.BatchNormalization) and not o.get("unfreeze_bn"): l.trainable = False
        compile_(m, o.get("ft_lr", 1e-5))
        h2 = fit(m, 7, cw, aug, seed)
        save("tl", v, seed, m, {k: h[k] + h2[k] for k in h2 if k in h}, time.time() - t)
        # NB : best_val_loss porte sur les deux phases ; les scores sont ceux du modèle final (fin de phase 2)
print("TERMINÉ", flush=True)
