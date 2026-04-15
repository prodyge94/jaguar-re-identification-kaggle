"""Run only E02 and E06."""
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

exec(open("run_mlp_experiments.py", encoding="utf-8").read().split('if __name__')[0])

REMAINING = [
    ("E02", make_cfg(
        run_id="mlp-e02-emb128", arch="MLPE02-Emb128",
        emb_dim=128, hidden_units=[512], activation="relu", dropout=0.0, lr=1e-3,
    )),
    ("E06", make_cfg(
        run_id="mlp-e06-lr1e4", arch="MLPE06-LR1e4-Deep512x256",
        emb_dim=32, hidden_units=[512, 256], activation="relu", dropout=0.3, lr=1e-4,
    )),
]

results = []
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
    vm = result["val_metrics"]
    print(f">>> {exp_id} done in {elapsed/60:.1f} min | ibmap={vm.get('best_val_ibmap',0):.4f} rank1={vm.get('best_val_rank1',0):.4f} <<<", flush=True)
    results.append((exp_id, vm))

print("\nDone! All 7 experiments complete.")
