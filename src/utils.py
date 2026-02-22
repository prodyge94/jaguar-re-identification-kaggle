from pathlib import Path
from datetime import datetime
import tensorflow as tf
import numpy as np
from typing import Any, Optional, Dict


def _safe_str(s:Any, maxlen: int = 120) -> str :

    s = str(s)
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    out = []

    for ch in s:
        out.append(ch if ch in allowed else "-")
    res = "".join(out)

    while "--" in res:
        res = res.replace("--", "-")

    return res.strip()

def build_model_name_base(
    model_type: Optional[str] = None,
    dataset: Optional[str] = None,
    lr: Optional[float] = None,
    batch_size: Optional[int] = None,
    optimizer: Optional[str] = None,
    seed: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
    add_timestamp: bool = True
) -> str:

    parts = []
    if model_type:
        parts.append(_safe_str(model_type))
    if dataset:
        parts.append("ds" + _safe_str(dataset))
    if lr is not None:
        try:
            lr_str = f"lr{lr:.0e}"
        except Exception:
            lr_str = "lr" + _safe_str(lr)
        parts.append(lr_str)
    if batch_size is not None:
        parts.append(f"bs{int(batch_size)}")
    if optimizer:
        parts.append("opt" + _safe_str(optimizer))
    if seed is not None:
        parts.append(f"seed{int(seed)}")
    if extra:
        for k, v in sorted(extra.items()):
            parts.append(f"{_safe_str(k)}{_safe_str(v)}")
    if add_timestamp:
        parts.append(datetime.now().strftime("ts%Y%m%d-%H%M%S"))
    base = "_".join(parts)
    return base or _safe_str("model")

def make_checkpoint_callback(
        base_name: str,
        ckpt_dir : Optional[Path] = None,
        monitor: str = "val_accuracy",
        save_best_only: bool = True,
        save_weights_only: bool = False,
        verbose: int = 1
):
    if ckpt_dir is None:
        ckpt_dir = Path.cwd() / "checkpoints"
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    #template = str(ckpt_dir / f"{base_name}_epoch{{epoch:02d}}_{monitor}{{{monitor}:.3f}}.keras")

    template = None
    if save_best_only:
        template = str(ckpt_dir / f"{base_name}.best.keras")
    else:
        template = str(ckpt_dir / f"{base_name}_epoch{{epoch:02d}}_{monitor}{{{monitor}:.3f}}.keras")

    cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=template,
        monitor=monitor,
        save_best_only=save_best_only,
        save_weights_only=save_weights_only,
        verbose=verbose
    )
    return cb

def save_model_with_metric(
        model,
        base_name: str,
        ckpt_dir: Optional[Path] = None,
        metric_name: str = "val_accuracy",
        metric_value: Optional[float] = None,
        add_timestamp: bool = True,
        ext:str=".keras"
) -> Path:

    allowed_exts = {".keras", ".h5", ".hdf5", ".tf"}

    if not isinstance(ext, str):
        raise ValueError("`ext` must be a string, ex: '.keras'")

    if not ext.startswith("."):
        ext = f".{ext}"

    ext = ext.lower()
    if ext not in allowed_exts:
        raise ValueError(f"Extension not allowed: {ext!r}. Allowed extensions: {sorted(allowed_exts)}")

    if ckpt_dir is None:
        ckpt_dir = Path.cwd() / "checkpoints"
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metric_part = ""
    if metric_value is not None:
        try:
            metric_part = f"_{metric_name}{float(metric_value):.3f}"
        except Exception:
            metric_part = f"_{metric_name}{_safe_str(metric_value)}"

    ts = datetime.now().strftime("_ts%Y%m%d-%H%M%S") if add_timestamp else ""
    fname = f"{base_name}_final{metric_part}{ts}{ext}"
    fname = _safe_str(fname, maxlen=200)  # sécurité finale
    out_path = ckpt_dir / fname

    try:
        model.save(str(out_path))
    except Exception as e:
        raise RuntimeError(f"Error when attempting to save moel : {e}") from e

    return out_path


def build_embedding_model(model: tf.keras.Model, embedding_layer_name: str) -> tf.keras.Model:
    if not str(embedding_layer_name).strip():
        raise ValueError("`embedding_layer_name` must be a non-empty string")

    try:
        embedding_layer = model.get_layer(str(embedding_layer_name))
    except ValueError as e:
        raise ValueError(f"Embedding layer not found: {embedding_layer_name}") from e

    try:
        model_inputs = model.inputs
    except Exception as e:
        raise ValueError(
            "Model has no defined inputs. Build/call the model once before extracting embeddings."
        ) from e

    return tf.keras.Model(
        inputs=model_inputs,
        outputs=embedding_layer.output,
        name=f"{model.name}_embedding",
    )


def cosine_similarity_matrix(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"`embeddings` must be 2D, got shape={x.shape}")

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.clip(norms, eps, None)
    return x @ x.T


def average_precision_from_relevance(rel: np.ndarray) -> float:
    rel = np.asarray(rel, dtype=np.int32)
    n_pos = int(rel.sum())
    if n_pos == 0:
        return float("nan")

    cumsum = np.cumsum(rel)
    ranks = np.arange(1, rel.size + 1, dtype=np.float32)
    prec_at_k = cumsum / ranks
    ap = (prec_at_k * rel).sum() / n_pos
    return float(ap)


def identity_balanced_map_from_similarity(
    similarity: np.ndarray,
    labels: np.ndarray,
    exclude_self: bool = True,
) -> Dict[str, Any]:
    labels = np.asarray(labels)
    if labels.ndim > 1:
        labels = np.argmax(labels, axis=1)
    labels = labels.astype(np.int64)

    n = labels.shape[0]
    if similarity.shape != (n, n):
        raise ValueError(
            f"`similarity` must have shape {(n, n)}, got {similarity.shape}"
        )

    ap_by_identity: Dict[int, list[float]] = {}
    valid_queries = 0

    for q in range(n):
        same_id = labels == labels[q]
        if exclude_self:
            same_id[q] = False

        # If no positives are present for this query, skip it.
        if not np.any(same_id):
            continue

        order = np.argsort(-similarity[q], kind="stable")
        if exclude_self:
            order = order[order != q]

        rel = same_id[order].astype(np.int32)
        ap_q = average_precision_from_relevance(rel)
        if np.isnan(ap_q):
            continue

        valid_queries += 1
        identity = int(labels[q])
        ap_by_identity.setdefault(identity, []).append(float(ap_q))

    if not ap_by_identity:
        raise ValueError(
            "No valid query was found to compute identity-balanced mAP."
        )

    mean_ap_per_identity = [float(np.mean(v)) for v in ap_by_identity.values()]
    val_id_map = float(np.mean(mean_ap_per_identity))

    return {
        "val_id_map": val_id_map,
        "valid_queries": int(valid_queries),
        "valid_identities": int(len(ap_by_identity)),
    }


def compute_val_identity_balanced_map(
    model: tf.keras.Model,
    val_ds: tf.data.Dataset,
    val_labels: np.ndarray,
    embedding_layer_name: str,
) -> Dict[str, Any]:
    embedding_model = build_embedding_model(
        model=model,
        embedding_layer_name=embedding_layer_name,
    )
    val_embeddings = embedding_model.predict(val_ds, verbose=0)
    similarity = cosine_similarity_matrix(val_embeddings)
    return identity_balanced_map_from_similarity(
        similarity=similarity,
        labels=val_labels,
        exclude_self=True,
    )
