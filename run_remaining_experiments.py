"""Run remaining experiments E03-E06 only."""
import os, json, random, time, sys
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# Force unbuffered output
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

# ── Import all infrastructure from the main script ──
exec(open("run_mlp_experiments.py", encoding="utf-8").read().split('if __name__')[0])

# ── Only E03-E06 ──
REMAINING = [
    ("E03", make_cfg(
        run_id="mlp-e03-deep2", arch="MLPE03-Deep512x256",
        emb_dim=32, hidden_units=[512, 256], activation="relu", dropout=0.0, lr=1e-3,
    )),
    ("E04", make_cfg(
        run_id="mlp-e04-deep3", arch="MLPE04-Deep512x256x128",
        emb_dim=32, hidden_units=[512, 256, 128], activation="relu", dropout=0.0, lr=1e-3,
    )),
    ("E05", make_cfg(
        run_id="mlp-e05-drop03", arch="MLPE05-Drop03-Deep512x256",
        emb_dim=32, hidden_units=[512, 256], activation="relu", dropout=0.3, lr=1e-3,
    )),
    ("E06", make_cfg(
        run_id="mlp-e06-lr1e4", arch="MLPE06-LR1e4-Deep512x256",
        emb_dim=32, hidden_units=[512, 256], activation="relu", dropout=0.3, lr=1e-4,
    )),
]

print(f"\n{'#'*60}")
print(f"# Running {len(REMAINING)} remaining MLP experiments (E03-E06)")
print(f"{'#'*60}\n")

results = []
total_start = time.time()

for exp_id, cfg in REMAINING:
    print(f"\n>>> Starting {exp_id} <<<", flush=True)
    t0 = time.time()
    result = run_experiment(
        config=cfg, build_fn=build_mlp_generic,
        full_train_df=full_train_df, train_split_df=train_split_df,
        val_split_df=val_split_df, num_classes=num_classes,
        seed=cfg.get("eval_seed", SEED),
    )
    elapsed = time.time() - t0
    results.append((exp_id, result["run_name"], result["val_metrics"], elapsed))
    print(f">>> {exp_id} done in {elapsed/60:.1f} min <<<", flush=True)

total_elapsed = time.time() - total_start
print(f"\n{'='*80}")
print(f"REMAINING EXPERIMENTS COMPLETE ({total_elapsed/60:.1f} min total)")
print(f"{'='*80}")
print(f"{'Exp':<6} {'best_ibmap':>12} {'best_r1':>10} {'best_r5':>10} {'best_r10':>10} {'Time':>8}")
print("-" * 60)
for exp_id, rn, vm, t in results:
    print(f"{exp_id:<6} {vm.get('best_val_ibmap',0):>12.5f} {vm.get('best_val_rank1',0):>10.5f} "
          f"{vm.get('best_val_rank5',0):>10.5f} {vm.get('best_val_rank10',0):>10.5f} {t/60:>7.1f}m")
print(f"\nTensorBoard: tensorboard --logdir {MODELS_ROOT}")
print("Done!")
