"""Run E02 and E06 - standalone (no exec hack)."""
import os, json, random, time, sys
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import tensorflow as tf

SEED = 42
tf.keras.utils.set_random_seed(SEED)
tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

AUTOTUNE = tf.data.AUTOTUNE
DETERMINISTIC_PARALLEL_CALLS = 1
PREFETCH_BUFFER_SIZE = 1
MODELS_ROOT = "./models"
os.makedirs(MODELS_ROOT, exist_ok=True)

from datetime import datetime
from pathlib import Path

# ── Minimal helpers ──

def slugify_kaggle(s, maxlen=120):
    s = str(s).strip().lower()
    out, prev = [], False
    for ch in s:
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            out.append(ch); prev = False
        elif not prev:
            out.append("-"); prev = True
    return "".join(out).strip("-")[:maxlen].strip("-")

def compact_float_tag(prefix, value):
    v = float(value)
    if v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e2):
        raw = f"{v:.0e}".replace("e-0","e-").replace("e+0","e").replace("e+","e")
    else:
        raw = f"{v:g}"
    return slugify_kaggle(f"{prefix}{raw.replace('.','p')}")

def make_run_name(cfg, maxlen=70):
    run_id = cfg.get("run_id", "run")
    h = w = int(cfg.get("img_size", 224))
    lr = cfg.get("lr", 1e-3)
    bs = int(cfg.get("batch_size", 32))
    ep = int(cfg.get("epochs", 1))
    seed = int(cfg.get("train_seed", SEED))
    parts = [slugify_kaggle(run_id, 24) or "run", compact_float_tag("lr", lr),
             f"bs{bs}", f"ep{ep}", f"r{h}x{w}"]
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = slugify_kaggle(f"s{seed}-{ts}", 28)
    budget = maxlen - len(suffix) - 1
    base = slugify_kaggle("-".join(parts), max(budget, 8)) or "exp"
    return f"{base}-{suffix}"

def run_dir(rn):
    return os.path.join(MODELS_ROOT, rn)

# ── Data ──

DATA_ROOT = Path("kaggle/input/competitions/jaguar-re-id").resolve()
full_train_df = pd.read_csv(DATA_ROOT / "train.csv").rename(columns={"ground_truth": "label"})
full_train_df["filename"] = full_train_df["filename"].astype(str)
full_train_df["label"] = full_train_df["label"].astype(str)
TRAIN_DIR = (DATA_ROOT / "train" / "train").resolve()
full_train_df["filepath"] = full_train_df["filename"].map(lambda f: str(TRAIN_DIR / f))

label2int = {l: i for i, l in enumerate(sorted(full_train_df["label"].unique()))}
full_train_df["label_int"] = full_train_df["label"].map(label2int).astype(np.int32)
num_classes = len(label2int)

full_train_df = full_train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
n_val = max(1, int(len(full_train_df) * 0.10))
val_split_df = full_train_df.iloc[:n_val].copy()
train_split_df = full_train_df.iloc[n_val:].copy()
print(f"Train: {len(train_split_df)} | Val: {len(val_split_df)} | Classes: {num_classes}", flush=True)

# ── Cache ──
CACHE_ROOT = Path(MODELS_ROOT).parent / "resized_cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

def trim_black(img, thresh=8.0):
    mask = tf.reduce_max(img, axis=-1) > thresh
    coords = tf.where(mask)
    if int(tf.shape(coords)[0]) == 0: return img
    return img[tf.reduce_min(coords[:,0]):tf.reduce_max(coords[:,0])+1,
               tf.reduce_min(coords[:,1]):tf.reduce_max(coords[:,1])+1, :]

def build_cache(paths, split, size, mode="trim_pad", thresh=8.0):
    tag = mode if mode != "trim_pad" else f"trim_pad-t{int(thresh)}"
    out = CACHE_ROOT / split / f"{size}x{size}-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    src_paths = pd.Series(paths).astype(str).drop_duplicates()
    n = 0; pm = {}
    for s in src_paths:
        d = out / f"{Path(s).stem}.png"; pm[s] = str(d)
        if d.exists(): continue
        img = tf.image.decode_image(tf.io.read_file(s), channels=3, expand_animations=False)
        img = tf.cast(img, tf.float32)
        img = trim_black(img, thresh)
        img = tf.image.resize_with_pad(img, size, size)
        tf.io.write_file(str(d), tf.io.encode_png(tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8)))
        n += 1
    print(f"[cache] {split} {size}x{size}: +{n} new", flush=True)
    return pm

# ── Dataset ──
def mk_opts():
    o = tf.data.Options(); o.experimental_deterministic = True; return o

def decode_img(p, sz=None):
    img = tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    if sz: img = tf.ensure_shape(img, [sz, sz, 3])
    else: img.set_shape([None, None, 3])
    return tf.cast(img, tf.float32)

def mk_train_ds(df, cfg):
    bs, sz, seed = cfg["batch_size"], int(cfg["img_size"]), int(cfg.get("train_seed", SEED))
    ds = tf.data.Dataset.from_tensor_slices((df["filepath"].values, df["label_int"].values))
    ds = ds.shuffle(10000, seed=seed, reshuffle_each_iteration=True).enumerate().with_options(mk_opts())
    def _m(i, ex):
        p, y = ex; img = decode_img(p, sz)
        s = tf.stack([tf.cast(seed, tf.int32), tf.cast(i, tf.int32)])
        img = tf.image.stateless_random_flip_left_right(img, s)
        return img, y
    return ds.map(_m, num_parallel_calls=1).batch(bs).prefetch(1)

def mk_val_ds(df, cfg):
    bs, sz = cfg["batch_size"], int(cfg["img_size"])
    ds = tf.data.Dataset.from_tensor_slices((df["filepath"].values, df["label_int"].values))
    ds = ds.with_options(mk_opts())
    return ds.map(lambda p,y: (decode_img(p, sz), y), num_parallel_calls=1).batch(bs).prefetch(1)

# ── Metrics ──
def cos_sim(q, g, eps=1e-12):
    q = np.asarray(q, np.float32); g = np.asarray(g, np.float32)
    q /= (np.linalg.norm(q, axis=1, keepdims=True) + eps)
    g /= (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    return q @ g.T

def ap_sorted(sr):
    sr = np.asarray(sr, np.int32); n = int(sr.sum())
    if n == 0: return np.nan
    return float((np.cumsum(sr) / np.arange(1, sr.size+1, dtype=np.float32) * sr).sum() / n)

def rank_k(sim, qi, gi, k):
    qi = np.asarray(qi); gi = np.asarray(gi)
    rel = gi[None,:] == qi[:,None]; valid = rel.any(axis=1)
    sim, rel = sim[valid], rel[valid]
    if len(sim) == 0: return 0.0
    idx = np.argsort(-sim, axis=1)[:, :min(k, sim.shape[1])]
    return float(np.take_along_axis(rel, idx, axis=1).any(axis=1).mean())

def ibmap(sim, qi, gi):
    rows = []
    for i in range(sim.shape[0]):
        rel = (gi == qi[i]).astype(np.int32)
        if rel.sum() == 0: continue
        a = ap_sorted(rel[np.argsort(-sim[i])])
        rows.append({"id": str(qi[i]), "ap": 0.0 if np.isnan(a) else float(a)})
    if not rows: return 0.0, pd.DataFrame()
    df = pd.DataFrame(rows)
    pid = df.groupby("id", as_index=False).agg(iap=("ap","mean"))
    return float(pid["iap"].mean()), pid

def qg_split(df, seed=42):
    rng = np.random.default_rng(seed); qi, gi = [], []
    for _, g in df.groupby("label"):
        if len(g) < 2: continue
        idx = g.index.to_numpy().copy(); rng.shuffle(idx)
        qi.append(idx[0]); gi.extend(idx[1:].tolist())
    return df.loc[qi].reset_index(drop=True), df.loc[gi].reset_index(drop=True)

# ── Callback ──
class IBMAPCallback(tf.keras.callbacks.Callback):
    def __init__(self, qdf, gdf, sz, bs, mn="val_ibmap"):
        super().__init__()
        self.qdf, self.gdf, self.sz, self.bs, self.mn = qdf.reset_index(drop=True), gdf.reset_index(drop=True), sz, bs, mn
    def _embs(self, paths):
        em = tf.keras.Model(self.model.input, self.model.get_layer("emb").output)
        ps = pd.Series(paths).astype(str).tolist()
        ds = tf.data.Dataset.from_tensor_slices(ps).with_options(mk_opts())
        ds = ds.map(lambda p: decode_img(p, self.sz), num_parallel_calls=1).batch(self.bs).prefetch(1)
        e = em.predict(ds, verbose=0).astype(np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if len(self.qdf) == 0: return
        qe = self._embs(self.qdf["filepath"]); ge = self._embs(self.gdf["filepath"])
        qi = self.qdf["label"].astype(str).values; gi = self.gdf["label"].astype(str).values
        sim = cos_sim(qe, ge)
        sc, pid = ibmap(sim, qi, gi)
        r1, r5, r10 = rank_k(sim,qi,gi,1), rank_k(sim,qi,gi,5), rank_k(sim,qi,gi,10)
        std = float(np.std(pid["iap"].values)) if len(pid) else 0.0
        p10 = float(np.percentile(pid["iap"].values, 10)) if len(pid) else 0.0
        logs[self.mn]=sc; logs["val_rank1"]=r1; logs["val_rank5"]=r5; logs["val_rank10"]=r10
        logs["val_identity_ap_std"]=std; logs["val_identity_ap_p10"]=p10
        print(f" - {self.mn}: {sc:.5f} - rank1: {r1:.5f} - rank5: {r5:.5f} - rank10: {r10:.5f}", flush=True)

# ── MLP builder ──
def build_mlp(cfg, input_shape, nc, rn):
    ed = int(cfg["emb_dim"]); hu = cfg.get("hidden_units",[512])
    act = cfg.get("activation","relu"); dr = float(cfg.get("dropout",0.0))
    inp = tf.keras.Input(input_shape); x = tf.keras.layers.Rescaling(1/255)(inp)
    x = tf.keras.layers.Flatten()(x)
    for u in hu:
        x = tf.keras.layers.Dense(u, activation=act)(x)
        if dr > 0: x = tf.keras.layers.Dropout(dr)(x)
    x = tf.keras.layers.Dense(ed, name="emb")(x)
    out = tf.keras.layers.Dense(nc, name="logits")(x)
    return tf.keras.Model(inp, out, name=rn)

# ── Run experiment ──
def run_exp(cfg):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(int(cfg.get("train_seed", SEED)))
    np.random.seed(int(cfg.get("train_seed", SEED)))
    random.seed(int(cfg.get("train_seed", SEED)))

    sz = int(cfg["img_size"])
    pm = build_cache(full_train_df["filepath"], "train", sz, cfg.get("resize_mode","trim_pad"), float(cfg.get("trim_black_thresh",8.0)))
    trn = train_split_df.copy(); val = val_split_df.copy()
    trn["filepath"] = trn["filepath"].map(pm); val["filepath"] = val["filepath"].map(pm)

    qdf, gdf = qg_split(val, seed=int(cfg.get("eval_seed", SEED)))
    rn = make_run_name(cfg); rd = run_dir(rn); os.makedirs(rd, exist_ok=True)
    mn = cfg.get("ibmap_metric_name", "val_ibmap")
    tb_dir = os.path.join(rd, "tb"); os.makedirs(tb_dir, exist_ok=True)
    ckpt = os.path.join(rd, "best_ibmap.weights.h5")

    print(f"\nRUN: {rn}  emb={cfg['emb_dim']} hidden={cfg.get('hidden_units',[512])} dr={cfg.get('dropout',0)} lr={cfg['lr']}", flush=True)

    cbs = [
        IBMAPCallback(qdf, gdf, sz, cfg["batch_size"], mn),
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor=mn, mode="max", save_best_only=True, save_weights_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor=mn, mode="max", patience=int(cfg.get("early_stopping_patience",10)), restore_best_weights=True, verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=tb_dir, update_freq="epoch"),
    ]

    model = build_mlp(cfg, (sz,sz,3), num_classes, rn)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["lr"]),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))

    history = model.fit(mk_train_ds(trn, cfg), validation_data=mk_val_ds(val, cfg),
                        epochs=cfg["epochs"], callbacks=cbs, verbose=1)

    vm = model.evaluate(mk_val_ds(val, cfg), return_dict=True, verbose=0)
    h = history.history
    for m in [mn, "val_rank1","val_rank5","val_rank10","val_identity_ap_std","val_identity_ap_p10"]:
        if m in h and len(h[m]):
            arr = np.asarray(h[m], np.float32)
            vm["last_"+m] = float(arr[-1])
            vm["best_"+m] = float(np.min(arr) if m == "val_identity_ap_std" else np.max(arr))

    # Save model as weights only to avoid h5py close bug
    model.save_weights(os.path.join(rd, "model.weights.h5"))
    with open(os.path.join(rd, "cfg.json"), "w") as f: json.dump(cfg, f, indent=2)
    with open(os.path.join(rd, "history.json"), "w") as f: json.dump(h, f, indent=2)
    with open(os.path.join(rd, "val_metrics.json"), "w") as f: json.dump(vm, f, indent=2)

    print(f"Saved: {rn} | best_ibmap={vm.get('best_val_ibmap',0):.4f}", flush=True)
    return rn, vm

# ── Run E02 + E06 ──
BASE = {"img_size":224,"resize_mode":"trim_pad","trim_black_thresh":8.0,"emb_dim":32,
        "lr":1e-3,"batch_size":64,"epochs":50,"train_seed":SEED,"eval_seed":SEED,"aug":"light",
        "ibmap_query_per_id":1,"ibmap_min_images_per_id":2,"ibmap_metric_name":"val_ibmap",
        "checkpoint_monitor":"val_ibmap","checkpoint_mode":"max","checkpoint_save_best_only":True,
        "early_stopping_patience":10,"tensorboard_update_freq":"epoch"}

def mk(**kw): c = dict(BASE); c.update(kw); return c

EXPS = [
    ("E02", mk(run_id="mlp-e02-emb128", arch="MLPE02-Emb128",
               emb_dim=128, hidden_units=[512], dropout=0.0, lr=1e-3)),
    ("E06", mk(run_id="mlp-e06-lr1e4", arch="MLPE06-LR1e4-Deep512x256",
               emb_dim=32, hidden_units=[512,256], dropout=0.3, lr=1e-4)),
]

for eid, cfg in EXPS:
    print(f"\n>>> {eid} <<<", flush=True)
    t0 = time.time()
    rn, vm = run_exp(cfg)
    print(f">>> {eid} done in {(time.time()-t0)/60:.1f}m | ibmap={vm.get('best_val_ibmap',0):.4f} <<<", flush=True)

print("\nDone!")
