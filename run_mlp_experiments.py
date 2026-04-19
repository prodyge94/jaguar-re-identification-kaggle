"""
Run all 10 MLP experiments (E00-E09) for TensorBoard comparison.
Execute from repo root: python run_mlp_experiments.py
"""
import os, json, random, time, sys

os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf

# ── Seeds ──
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

# ── Paths ──
MODELS_ROOT = "./models"
os.makedirs(MODELS_ROOT, exist_ok=True)

from datetime import datetime
from pathlib import Path


def slugify_kaggle(s: str, maxlen: int = 120) -> str:
    s = str(s).strip().lower()
    out, prev_dash = [], False
    for ch in s:
        is_alnum = ("a" <= ch <= "z") or ("0" <= ch <= "9")
        if is_alnum:
            out.append(ch)
            prev_dash = False
        elif not prev_dash:
            out.append("-")
            prev_dash = True
    return "".join(out).strip("-")[:maxlen].strip("-")


def compact_float_tag(prefix: str, value: float) -> str:
    v = float(value)
    if v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e2):
        raw = f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")
    else:
        raw = f"{v:g}"
    return slugify_kaggle(f"{prefix}{raw.replace('.', 'p')}")


def make_run_name(cfg, run_id=None, maxlen=70):
    run_id = run_id or cfg.get("run_id", "run")
    img_size = cfg.get("img_size", 224)
    if isinstance(img_size, (list, tuple)):
        h, w = int(img_size[0]), int(img_size[1])
    else:
        h = w = int(img_size)
    lr = cfg.get("lr", cfg.get("learning_rate", 1e-3))
    batch_size = int(cfg.get("batch_size", 32))
    epochs = int(cfg.get("epochs", 1))
    seed = int(cfg.get("train_seed", cfg.get("seed", SEED)))
    base_parts = [
        slugify_kaggle(run_id, maxlen=24) or "run",
        compact_float_tag("lr", lr),
        f"bs{batch_size}",
        f"ep{epochs}",
        f"r{h}x{w}",
    ]
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = slugify_kaggle(f"s{seed}-{ts}", maxlen=28)
    base_budget = maxlen - len(suffix) - 1
    base_slug = slugify_kaggle("-".join(base_parts), maxlen=max(base_budget, 8)) or "exp"
    run_name = f"{base_slug}-{suffix}"
    if not run_name:
        return "run"
    if not (run_name[0].isalnum() or run_name[0] == "."):
        run_name = f"run-{run_name}"
    return run_name


def run_dir(run_name):
    return os.path.join(MODELS_ROOT, run_name)


def save_run(run_name, cfg, model):
    d = run_dir(run_name)
    os.makedirs(d, exist_ok=True)
    model.save(os.path.join(d, "model.keras"))
    with open(os.path.join(d, "cfg.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def list_runs():
    if not os.path.exists(MODELS_ROOT):
        return []
    return sorted(
        [x for x in os.listdir(MODELS_ROOT) if os.path.isdir(os.path.join(MODELS_ROOT, x))]
    )


# ── Data loading ──

def first_existing_path(candidates):
    for candidate in candidates:
        p = Path(candidate).expanduser()
        if p.exists():
            return p
    readable = "\n".join([f" - {c}" for c in candidates])
    raise FileNotFoundError(f"No valid path found:\n{readable}")


DATA_ROOT = first_existing_path([
    "kaggle/input/competitions/jaguar-re-id",
    "../kaggle/input/competitions/jaguar-re-id",
    "../../kaggle/input/competitions/jaguar-re-id",
]).resolve()

TRAIN_CSV = DATA_ROOT / "train.csv"
TRAIN_ORIG_DIR = (DATA_ROOT / "train" / "train").resolve()
TEST_IMG_DIR = (DATA_ROOT / "test" / "test").resolve()

full_train_df = pd.read_csv(TRAIN_CSV).rename(columns={"ground_truth": "label"})
full_train_df["filename"] = full_train_df["filename"].astype(str)
full_train_df["label"] = full_train_df["label"].astype(str)
full_train_df["filepath"] = full_train_df["filename"].map(lambda f: str(TRAIN_ORIG_DIR / f))

label2int = {label: i for i, label in enumerate(sorted(full_train_df["label"].unique()))}
full_train_df["label_int"] = full_train_df["label"].map(label2int).astype(np.int32)
num_classes = len(label2int)

VAL_FRAC = 0.10
full_train_df = full_train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
n_val = max(1, int(len(full_train_df) * VAL_FRAC))
val_split_df = full_train_df.iloc[:n_val].copy()
train_split_df = full_train_df.iloc[n_val:].copy()

print(f"DATA_ROOT: {DATA_ROOT}")
print(f"Train: {len(train_split_df)} | Val: {len(val_split_df)} | Classes: {num_classes}")


# ── Image cache ──

RESIZED_CACHE_ROOT = Path(MODELS_ROOT).parent / "resized_cache"
RESIZED_CACHE_ROOT.mkdir(parents=True, exist_ok=True)


def trim_black_borders(img, threshold=8.0):
    mask = tf.reduce_max(img, axis=-1) > float(threshold)
    coords = tf.where(mask)
    if int(tf.shape(coords)[0]) == 0:
        return img
    y0 = tf.reduce_min(coords[:, 0])
    y1 = tf.reduce_max(coords[:, 0])
    x0 = tf.reduce_min(coords[:, 1])
    x1 = tf.reduce_max(coords[:, 1])
    return img[y0 : y1 + 1, x0 : x1 + 1, :]


def preprocess_for_cache(img, target_size, resize_mode="stretch", trim_black_thresh=8.0):
    img = tf.cast(img, tf.float32)
    mode = str(resize_mode).lower()
    if mode == "stretch":
        return tf.image.resize(img, [target_size, target_size])
    if mode == "pad":
        return tf.image.resize_with_pad(img, target_size, target_size)
    if mode == "trim_pad":
        img = trim_black_borders(img, threshold=trim_black_thresh)
        return tf.image.resize_with_pad(img, target_size, target_size)
    raise ValueError(f"Unknown resize_mode={resize_mode}")


def build_cache_map(paths, split, target_size, resize_mode="stretch", trim_black_thresh=8.0):
    mode = str(resize_mode).lower()
    mode_tag = mode if mode != "trim_pad" else f"trim_pad-t{int(trim_black_thresh)}"
    out_dir = RESIZED_CACHE_ROOT / split / f"{target_size}x{target_size}-{mode_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_paths = pd.Series(paths).astype(str).drop_duplicates()
    created = 0
    path_map = {}
    for src in src_paths:
        dst = out_dir / f"{Path(src).stem}.png"
        path_map[src] = str(dst)
        if dst.exists():
            continue
        img = tf.io.read_file(src)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = preprocess_for_cache(img, target_size=target_size, resize_mode=mode, trim_black_thresh=trim_black_thresh)
        img = tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8)
        tf.io.write_file(str(dst), tf.io.encode_png(img))
        created += 1
    print(f"[cache] {split} {target_size}x{target_size} mode={mode_tag}: +{created} new")
    return path_map


# ── Dataset builders ──

def make_dataset_options():
    options = tf.data.Options()
    options.experimental_deterministic = True
    return options


def make_stateless_seed(example_index, base_seed):
    return tf.stack([tf.cast(base_seed, tf.int32), tf.cast(example_index, tf.int32)], axis=0)


def decode_image(path, target_size=None):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    if target_size is None:
        img.set_shape([None, None, 3])
    else:
        img = tf.ensure_shape(img, [int(target_size), int(target_size), 3])
    img = tf.cast(img, tf.float32)
    return img


def augment(img, level, seed):
    seed = tf.cast(seed, tf.int32)
    if level == "none":
        return img
    if level == "light":
        return tf.image.stateless_random_flip_left_right(img, seed)
    return img


def make_train_ds(df, cfg):
    bs = cfg["batch_size"]
    img_size = int(cfg["img_size"])
    aug = cfg.get("aug", "light")
    train_seed = int(cfg.get("train_seed", SEED))
    paths = df["filepath"].values
    labels = df["label_int"].values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.shuffle(10_000, seed=train_seed, reshuffle_each_iteration=True)
    ds = ds.enumerate()
    ds = ds.with_options(make_dataset_options())

    def _map(example_index, example):
        p, y = example
        img = decode_image(p, target_size=img_size)
        aug_seed = make_stateless_seed(example_index, train_seed)
        img = augment(img, aug, aug_seed)
        return img, y

    ds = ds.map(_map, num_parallel_calls=DETERMINISTIC_PARALLEL_CALLS)
    ds = ds.batch(bs).prefetch(PREFETCH_BUFFER_SIZE)
    return ds


def make_val_ds(df, cfg):
    bs = cfg["batch_size"]
    img_size = int(cfg["img_size"])
    paths = df["filepath"].values
    labels = df["label_int"].values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.with_options(make_dataset_options())

    def _map(p, y):
        img = decode_image(p, target_size=img_size)
        return img, y

    ds = ds.map(_map, num_parallel_calls=DETERMINISTIC_PARALLEL_CALLS)
    ds = ds.batch(bs).prefetch(PREFETCH_BUFFER_SIZE)
    return ds


# ── Training infrastructure ──

def build_cached_train_val_splits(config, full_train_dataframe, train_split_dataframe, validation_split_dataframe):
    image_size = int(config["img_size"])
    resize_mode = config.get("resize_mode", "stretch")
    trim_thresh = float(config.get("trim_black_thresh", 8.0))
    train_path_mapping = build_cache_map(
        full_train_dataframe["filepath"], split="train",
        target_size=image_size, resize_mode=resize_mode, trim_black_thresh=trim_thresh,
    )
    trn = train_split_dataframe.copy()
    val = validation_split_dataframe.copy()
    trn["filepath"] = trn["filepath"].map(train_path_mapping)
    val["filepath"] = val["filepath"].map(train_path_mapping)
    return image_size, trn, val


def build_embedding_model(classification_model, embedding_layer_name="emb", emb_layer_name=None):
    if emb_layer_name is not None:
        embedding_layer_name = emb_layer_name
    return tf.keras.Model(
        inputs=classification_model.input,
        outputs=classification_model.get_layer(embedding_layer_name).output,
        name=f"{classification_model.name}-{embedding_layer_name}",
    )


def compute_embeddings_for_paths(embedding_model, file_paths, batch_size, img_size):
    normalized = pd.Series(file_paths).astype(str).tolist()
    ds = tf.data.Dataset.from_tensor_slices(normalized)
    ds = ds.with_options(make_dataset_options())
    ds = ds.map(lambda p: decode_image(p, target_size=img_size), num_parallel_calls=DETERMINISTIC_PARALLEL_CALLS)
    ds = ds.batch(int(batch_size)).prefetch(PREFETCH_BUFFER_SIZE)
    embeddings = embedding_model.predict(ds, verbose=0).astype(np.float32)
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    return normalized, embeddings


def cosine_similarity_matrix(q, g, eps=1e-12):
    q = np.asarray(q, dtype=np.float32)
    g = np.asarray(g, dtype=np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + eps)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    return q @ g.T


def average_precision_from_sorted_relevance(sorted_relevance):
    sr = np.asarray(sorted_relevance, dtype=np.int32)
    n_pos = int(sr.sum())
    if n_pos == 0:
        return np.nan
    cumhits = np.cumsum(sr)
    ranks = np.arange(1, sr.size + 1, dtype=np.float32)
    return float((cumhits / ranks * sr).sum() / n_pos)


def rank_at_k(sim, qids, gids, k, skip_empty=True):
    sim = np.asarray(sim, dtype=np.float32)
    qids = np.asarray(qids).astype(str)
    gids = np.asarray(gids).astype(str)
    rel = gids[None, :] == qids[:, None]
    valid = rel.any(axis=1)
    if skip_empty:
        sim, rel = sim[valid], rel[valid]
    if len(sim) == 0:
        return 0.0
    ek = min(max(k, 1), sim.shape[1])
    idx = np.argsort(-sim, axis=1, kind="mergesort")[:, :ek]
    topk = np.take_along_axis(rel, idx, axis=1)
    return float(topk.any(axis=1).mean())


def identity_balanced_map(sim, qids, gids, skip_empty=True):
    sim = np.asarray(sim, dtype=np.float32)
    qids = np.asarray(qids)
    gids = np.asarray(gids)
    rows = []
    for qi in range(sim.shape[0]):
        rel = (gids == qids[qi]).astype(np.int32)
        if int(rel.sum()) == 0 and skip_empty:
            continue
        idx = np.argsort(-sim[qi], kind="mergesort")
        ap = average_precision_from_sorted_relevance(rel[idx])
        if np.isnan(ap):
            ap = 0.0
        rows.append({"identity": str(qids[qi]), "ap": float(ap)})
    if not rows:
        return 0.0, pd.DataFrame(), pd.DataFrame()
    qdf = pd.DataFrame(rows)
    pid = qdf.groupby("identity", as_index=False).agg(identity_ap=("ap", "mean"))
    score = float(pid["identity_ap"].mean())
    return score, qdf, pid


def build_query_gallery_split(df, id_col="label", query_per_id=1, min_images=2, seed=42):
    rng = np.random.default_rng(seed)
    qi, gi = [], []
    for _, g in df.groupby(id_col):
        if len(g) < min_images:
            continue
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        nq = min(int(query_per_id), len(idx) - 1)
        if nq <= 0:
            continue
        qi.extend(idx[:nq].tolist())
        gi.extend(idx[nq:].tolist())
    return df.loc[qi].copy().reset_index(drop=True), df.loc[gi].copy().reset_index(drop=True)


class IdentityBalancedMAPCallback(tf.keras.callbacks.Callback):
    def __init__(self, query_df, gallery_df, img_size, batch_size=64,
                 embedding_layer_name="emb", metric_name="val_ibmap"):
        super().__init__()
        self.query_df = query_df.copy().reset_index(drop=True)
        self.gallery_df = gallery_df.copy().reset_index(drop=True)
        self.img_size = int(img_size)
        self.batch_size = int(batch_size)
        self.embedding_layer_name = embedding_layer_name
        self.metric_name = metric_name

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if len(self.query_df) == 0 or len(self.gallery_df) == 0:
            for m in [self.metric_name, "val_rank1", "val_rank5", "val_rank10",
                      "val_identity_ap_std", "val_identity_ap_p10"]:
                logs[m] = 0.0
            return

        emb_model = build_embedding_model(self.model, embedding_layer_name=self.embedding_layer_name)
        _, qe = compute_embeddings_for_paths(emb_model, self.query_df["filepath"], self.batch_size, self.img_size)
        _, ge = compute_embeddings_for_paths(emb_model, self.gallery_df["filepath"], self.batch_size, self.img_size)
        qids = self.query_df["label"].astype(str).values
        gids = self.gallery_df["label"].astype(str).values
        sim = cosine_similarity_matrix(qe, ge)
        score, _, pid = identity_balanced_map(sim, qids, gids)
        r1 = rank_at_k(sim, qids, gids, k=1)
        r5 = rank_at_k(sim, qids, gids, k=5)
        r10 = rank_at_k(sim, qids, gids, k=10)
        ap_std = float(np.std(pid["identity_ap"].values, ddof=0)) if len(pid) else 0.0
        ap_p10 = float(np.percentile(pid["identity_ap"].values, 10)) if len(pid) else 0.0

        logs[self.metric_name] = float(score)
        logs["val_rank1"] = r1
        logs["val_rank5"] = r5
        logs["val_rank10"] = r10
        logs["val_identity_ap_std"] = ap_std
        logs["val_identity_ap_p10"] = ap_p10
        print(f" - {self.metric_name}: {score:.5f} - val_rank1: {r1:.5f} - val_rank5: {r5:.5f} - val_rank10: {r10:.5f}")


def build_optimizer(config):
    """Build optimizer from config. Supports Adam, SGD (with optional momentum)."""
    opt_name = str(config.get("optimizer", "adam")).lower()
    lr = float(config.get("lr", 1e-3))
    if opt_name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    if opt_name in ("sgd", "sgd_momentum"):
        momentum = float(config.get("momentum", 0.9 if opt_name == "sgd_momentum" else 0.0))
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=momentum)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_training_callbacks(config, run_directory_path, query_df, gallery_df, metric_name):
    tb_dir = os.path.join(run_directory_path, "tb")
    os.makedirs(tb_dir, exist_ok=True)
    ckpt_path = os.path.join(run_directory_path, "best_ibmap.keras")
    cbs = [
        IdentityBalancedMAPCallback(
            query_df=query_df, gallery_df=gallery_df,
            img_size=config["img_size"], batch_size=config["batch_size"],
            embedding_layer_name="emb", metric_name=metric_name,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            monitor=config.get("checkpoint_monitor", metric_name),
            mode=config.get("checkpoint_mode", "max"),
            save_best_only=config.get("checkpoint_save_best_only", True),
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=metric_name, mode="max",
            patience=int(config.get("early_stopping_patience", 15)),
            min_delta=float(config.get("early_stopping_min_delta", 0.0)),
            restore_best_weights=config.get("early_stopping_restore_best_weights", True),
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=tb_dir,
            update_freq=config.get("tensorboard_update_freq", "epoch"),
        ),
    ]
    return cbs, tb_dir, ckpt_path


def update_val_metrics(val_metrics, history, metric_name):
    tracked = [metric_name, "val_rank1", "val_rank5", "val_rank10",
               "val_identity_ap_std", "val_identity_ap_p10"]
    h = history.history
    for m in tracked:
        if m in h and len(h[m]) > 0:
            arr = np.asarray(h[m], dtype=np.float32)
            val_metrics["last_" + m] = float(arr[-1])
            if m == "val_identity_ap_std":
                val_metrics["best_" + m] = float(np.min(arr))
            else:
                val_metrics["best_" + m] = float(np.max(arr))
    return val_metrics


def run_experiment(config, build_fn, full_train_df, train_split_df, val_split_df, num_classes, seed=42):
    train_seed = int(config.get("train_seed", SEED))
    eval_seed = int(config.get("eval_seed", seed))
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(train_seed)
    np.random.seed(train_seed)
    random.seed(train_seed)

    img_size, trn_df, vl_df = build_cached_train_val_splits(config, full_train_df, train_split_df, val_split_df)
    q_df, g_df = build_query_gallery_split(
        vl_df, id_col="label",
        query_per_id=config.get("ibmap_query_per_id", 1),
        min_images=config.get("ibmap_min_images_per_id", 2),
        seed=eval_seed,
    )

    run_name = make_run_name(config)
    rd = run_dir(run_name)
    os.makedirs(rd, exist_ok=True)
    metric_name = config.get("ibmap_metric_name", "val_ibmap")

    opt_label = config.get("optimizer", "adam")
    print(f"\n{'='*60}")
    print(f"RUN: {run_name}")
    print(f"  arch={config.get('arch')} emb_dim={config.get('emb_dim')} "
          f"hidden={config.get('hidden_units', [512])} dropout={config.get('dropout', 0.0)} "
          f"bn={config.get('batch_norm', False)} lr={config.get('lr')} opt={opt_label}")
    print(f"  query={len(q_df)} gallery={len(g_df)} "
          f"identities={q_df['label'].nunique() if len(q_df) else 0}")
    print(f"{'='*60}")

    cbs, tb_dir, ckpt_path = build_training_callbacks(config, rd, q_df, g_df, metric_name)

    model = build_fn(config=config, input_shape=(img_size, img_size, 3),
                     num_classes=num_classes, run_name=run_name)

    train_ds = make_train_ds(trn_df, config)
    val_ds = make_val_ds(vl_df, config)

    model.compile(
        optimizer=build_optimizer(config),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )

    history = model.fit(train_ds, validation_data=val_ds, epochs=config["epochs"],
                        callbacks=cbs, verbose=1)

    val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
    val_metrics = update_val_metrics(val_metrics, history, metric_name)

    save_run(run_name, config, model)
    with open(os.path.join(rd, "history.json"), "w") as f:
        json.dump(history.history, f, indent=2)
    with open(os.path.join(rd, "val_metrics.json"), "w") as f:
        json.dump(val_metrics, f, indent=2)

    print(f"Run saved: {run_name}")
    print(f"  best_val_ibmap: {val_metrics.get('best_val_ibmap', 'N/A')}")
    return {
        "run_name": run_name,
        "tb_dir": tb_dir,
        "model": model,
        "history": history,
        "val_metrics": val_metrics,
    }


# ═══════════════════════════════════════════════════════════════
# MLP builder — supports ReLU/Tanh, Dropout, Batch Normalization
# ═══════════════════════════════════════════════════════════════

def build_mlp_generic(config, input_shape, num_classes, run_name):
    emb_dim = int(config["emb_dim"])
    hidden_units = config.get("hidden_units", [512])
    activation = config.get("activation", "relu")
    dropout_rate = float(config.get("dropout", 0.0))
    use_bn = bool(config.get("batch_norm", False))

    inputs = tf.keras.Input(input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.Flatten()(x)

    for units in hidden_units:
        x = tf.keras.layers.Dense(units)(x)
        if use_bn:
            x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation(activation)(x)
        if dropout_rate > 0:
            x = tf.keras.layers.Dropout(dropout_rate)(x)

    x = tf.keras.layers.Dense(emb_dim, name="emb")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs, logits, name=run_name)


# ═══════════════════════════════════════════════════════════════
# Base config and experiments
# ═══════════════════════════════════════════════════════════════

BASE_MLP_CFG = {
    "img_size": 224,
    "resize_mode": "trim_pad",
    "trim_black_thresh": 8.0,
    "emb_dim": 64,
    "hidden_units": [512],
    "activation": "relu",
    "dropout": 0.0,
    "batch_norm": False,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.0,
    "batch_size": 64,
    "epochs": 100,
    "train_seed": SEED,
    "eval_seed": SEED,
    "aug": "light",
    "ibmap_query_per_id": 1,
    "ibmap_min_images_per_id": 2,
    "ibmap_metric_name": "val_ibmap",
    "checkpoint_monitor": "val_ibmap",
    "checkpoint_mode": "max",
    "checkpoint_save_best_only": True,
    "early_stopping_patience": 15,
    "early_stopping_min_delta": 0.0,
    "early_stopping_restore_best_weights": True,
    "tensorboard_update_freq": "epoch",
}


def make_cfg(**overrides):
    cfg = dict(BASE_MLP_CFG)
    cfg.update(overrides)
    return cfg


# ── E00 : Baseline — [512] ReLU, Adam lr=1e-3, emb=64
# Point de départ : architecture MLP minimale avec un seul bloc dense.
# On établit une référence pour mesurer l'impact de chaque changement futur.

# ── E01 : Activation Tanh — même config que E00 mais avec Tanh
# Hypothèse : Tanh sature-t-elle plus vite que ReLU, comme dans les CNN ?
# On isole l'effet de l'activation avant toute autre modification.

# ── E02 : LR élevé — Adam lr=1e-2
# Hypothèse : un LR plus grand accélère-t-il la convergence ou déstabilise-t-il ?
# Même architecture que E00 pour isoler l'effet du LR.

# ── E03 : LR faible — Adam lr=1e-4
# Hypothèse : un LR plus petit donne-t-il une convergence plus propre ?
# On donne plus de patience (20 epochs) pour compenser la convergence lente.

# ── E04 : SGD + momentum — SGD lr=1e-2, momentum=0.9
# Hypothèse : SGD avec momentum (comme dans les CNN) est-il compétitif face à Adam ?
# On garde la même architecture de E00 pour une comparaison directe.

# ── E05 : Embedding dim=128 — même config que E00 mais emb_dim=128
# Hypothèse : plus de dimensions d'embedding => meilleure séparabilité des identités.
# L'embedding est le goulot d'étranglement pour le ranking cosinus.

# ── E06 : Profondeur — [512, 256], emb=64, Adam lr=1e-3
# Hypothèse : 2 couches cachées permettent-elles d'apprendre des features plus abstraites ?
# On compare avec E00 (même emb_dim, même optimizer) en ajoutant uniquement de la profondeur.

# ── E07 : Profondeur + grande dim — [512, 256], emb=128, Adam lr=1e-3
# Hypothèse : combiner plus de profondeur (E06) ET plus de dim d'embedding (E05) donne le meilleur résultat ?
# C'est l'architecture la plus riche testée jusqu'ici.

# ── E08 : Dropout sur meilleure config — [512, 256], emb=128, dropout=0.3
# Hypothèse : si E07 sur-apprend, le dropout améliore-t-il la généralisation ?
# On s'appuie sur la meilleure architecture observée (E07) pour tester la régularisation.

# ── E09 : Batch Normalization sur meilleure config — [512, 256], emb=128, BN=True
# Hypothèse : la BN stabilise-t-elle l'apprentissage et améliore-t-elle les performances ?
# La BN normalise les activations inter-couches, ce qui peut accélérer et stabiliser la convergence.

# ── 5 seeds pour mesurer la variance inter-run ──
SEEDS = [42, 123, 456, 789, 1337]

# Base experiment definitions (sans seed)
_BASE_EXPERIMENTS = [
    ("E00", dict(
        arch="MLPE00-Baseline",
        emb_dim=64, hidden_units=[512], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E01", dict(
        arch="MLPE01-Tanh",
        emb_dim=64, hidden_units=[512], activation="tanh", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E02", dict(
        arch="MLPE02-LR1e2",
        emb_dim=64, hidden_units=[512], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-2,
    )),
    ("E03", dict(
        arch="MLPE03-LR1e4",
        emb_dim=64, hidden_units=[512], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-4,
        early_stopping_patience=20,
    )),
    ("E04", dict(
        arch="MLPE04-SGDMomentum",
        emb_dim=64, hidden_units=[512], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="sgd_momentum", lr=1e-2, momentum=0.9,
    )),
    ("E05", dict(
        arch="MLPE05-Emb128",
        emb_dim=128, hidden_units=[512], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E06", dict(
        arch="MLPE06-Deep512x256",
        emb_dim=64, hidden_units=[512, 256], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E07", dict(
        arch="MLPE07-Deep512x256-Emb128",
        emb_dim=128, hidden_units=[512, 256], activation="relu", dropout=0.0,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E08", dict(
        arch="MLPE08-Dropout03",
        emb_dim=128, hidden_units=[512, 256], activation="relu", dropout=0.3,
        batch_norm=False, optimizer="adam", lr=1e-3,
    )),
    ("E09", dict(
        arch="MLPE09-BatchNorm",
        emb_dim=128, hidden_units=[512, 256], activation="relu", dropout=0.0,
        batch_norm=True, optimizer="adam", lr=1e-3,
    )),
]

# Expand: chaque expérience × 5 seeds
# Nommage clair : mlp-e00-baseline-s42, mlp-e00-baseline-s123, etc.
EXPERIMENTS = []
for exp_id, overrides in _BASE_EXPERIMENTS:
    exp_slug = exp_id.lower()  # e00, e01, ...
    arch_slug = overrides["arch"].lower().replace("mlpe0", "").replace("mlpe", "").split("-", 1)[-1]
    for seed in SEEDS:
        run_id = f"mlp-{exp_slug}-{arch_slug}-s{seed}"
        cfg = make_cfg(run_id=run_id, train_seed=seed, eval_seed=seed, **overrides)
        EXPERIMENTS.append((f"{exp_id}-s{seed}", cfg))


# ═══════════════════════════
# Run all experiments
# ═══════════════════════════

if __name__ == "__main__":
    # Optionally run a subset: python run_mlp_experiments.py E02 E03
    subset = sys.argv[1:] if len(sys.argv) > 1 else None

    to_run = [(eid, cfg) for eid, cfg in EXPERIMENTS if subset is None or eid in subset]

    print(f"\n{'#'*60}")
    print(f"# Running {len(to_run)} MLP experiments")
    print(f"# Device: CPU")
    print(f"# Max epochs: {BASE_MLP_CFG['epochs']} (early stopping patience={BASE_MLP_CFG['early_stopping_patience']})")
    if subset:
        print(f"# Subset: {subset}")
    print(f"{'#'*60}\n")

    results = []
    total_start = time.time()

    for exp_id, cfg in to_run:
        print(f"\n>>> Starting {exp_id} <<<")
        t0 = time.time()
        result = run_experiment(
            config=cfg,
            build_fn=build_mlp_generic,
            full_train_df=full_train_df,
            train_split_df=train_split_df,
            val_split_df=val_split_df,
            num_classes=num_classes,
            seed=cfg.get("eval_seed", SEED),
        )
        elapsed = time.time() - t0
        results.append((exp_id, result["run_name"], result["val_metrics"], elapsed))
        print(f">>> {exp_id} done in {elapsed/60:.1f} min <<<")

    total_elapsed = time.time() - total_start

    print(f"\n\n{'='*80}")
    print(f"ALL EXPERIMENTS COMPLETE  ({total_elapsed/60:.1f} min total)")
    print(f"{'='*80}")
    print(f"{'Exp':<6} {'best_ibmap':>12} {'best_r1':>10} {'best_r5':>10} {'best_r10':>10} {'Time':>8}")
    print("-" * 60)
    for exp_id, rn, vm, t in results:
        ibmap = vm.get("best_val_ibmap", 0)
        r1 = vm.get("best_val_rank1", 0)
        r5 = vm.get("best_val_rank5", 0)
        r10 = vm.get("best_val_rank10", 0)
        print(f"{exp_id:<6} {ibmap:>12.5f} {r1:>10.5f} {r5:>10.5f} {r10:>10.5f} {t/60:>7.1f}m")

    print(f"\nTensorBoard: tensorboard --logdir {MODELS_ROOT}")
    print("Done!")
