"""Score predictions and save them in one consistent format for every model."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RESULTS = "results/results.csv"
KEYS = ["model", "dataset", "split", "seed"]


def score(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_results(rows):
    """Add rows to results.csv. Rerunning a model replaces its old rows instead of duplicating them."""
    new = pd.DataFrame(rows)
    if os.path.exists(RESULTS):
        new = pd.concat([pd.read_csv(RESULTS), new]).drop_duplicates(subset=KEYS, keep="last")
    os.makedirs("results", exist_ok=True)
    new.sort_values(KEYS).to_csv(RESULTS, index=False)


def save_predictions(test, pred, model, dataset, split, seed):
    """Keep every test-set prediction: the error analysis in Phase 4 needs them."""
    os.makedirs("results/predictions", exist_ok=True)
    out = test[["smiles", "logS"]].copy()
    out["pred"] = pred
    out["error"] = out["pred"] - out["logS"]
    out.to_csv(f"results/predictions/{dataset}_{model}_{split}_seed{seed}.csv", index=False)
