"""compare_constraint_model.py: logistic regression
Requires: numpy, pandas
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "human_vs_pythia" / "tokens_full.csv"
OUT = SRC.parent / "12_constraint_model.csv"

PREDICTORS = ["object_length", "definite", "concrete", "compositional"]
LABELS = {"object_length": "object length (per word)", "definite": "definite (vs. indefinite)",
          "concrete": "concrete (vs. non-concrete)",
          "compositional": "compositional (vs. non-compositional)"}


def fit_logistic(X, y, iterations=50):
    b = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b, 1 / (1 + np.exp(-X @ b))


def clustered_se(X, y, p, clusters):
    bread = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    score = X * (y - p)[:, None]
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(clusters):
        s = score[clusters == g].sum(axis=0)
        meat += np.outer(s, s)
    n, k, G = X.shape[0], X.shape[1], len(np.unique(clusters))
    correction = G / (G - 1) * (n - 1) / (n - k)
    return np.sqrt(np.diag(correction * bread @ meat @ bread))


def concordance(y, p):
    ranks = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def design(d, preds):
    return np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in preds])


def vif(d):
    out = {}
    for c in PREDICTORS:
        others = [o for o in PREDICTORS if o != c]
        X = design(d, others)
        y = d[c].to_numpy(float)
        resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - resid.var() / y.var()
        out[c] = 1 / (1 - r2)
    return out


def run_model(d, outcome, name):
    y = d[outcome].to_numpy(float)
    X = design(d, PREDICTORS)
    b, p = fit_logistic(X, y)
    se = clustered_se(X, y, p, d.VerbPart.to_numpy())
    c_full = concordance(y, p)
    rows = []
    for i, c in enumerate(PREDICTORS, start=1):
        z = b[i] / se[i]
        reduced = [o for o in PREDICTORS if o != c]
        _, p_red = fit_logistic(design(d, reduced), y)
        rows.append({"model": name, "constraint": LABELS[c],
                     "odds_ratio": math.exp(b[i]),
                     "ci_low": math.exp(b[i] - 1.96 * se[i]), "ci_high": math.exp(b[i] + 1.96 * se[i]),
                     "p": math.erfc(abs(z) / math.sqrt(2)),
                     "importance_C_drop": c_full - concordance(y, p_red)})
    t = pd.DataFrame(rows)
    t["rank"] = t.importance_C_drop.rank(ascending=False).astype(int)
    return t, c_full


def main():
    d = pd.read_csv(SRC)
    d["object_length"] = d.DirObjWordLength
    d["definite"] = (d.DirObjDefiniteness == "def").astype(int)
    d["concrete"] = (d.DirObjConcreteness == "Concrete").astype(int)
    d["compositional"] = (d.Semantics == "compositional").astype(int)

    a, c_a = run_model(d, "human_split", "A: corpus data")
    b, c_b = run_model(d, "pythia_split", "B: Pythia")
    v = vif(d)
    t = pd.concat([a, b], ignore_index=True)
    t["overlap_VIF"] = t.constraint.map({LABELS[k]: x for k, x in v.items()})
    t["model_C"] = t.model.map({"A: corpus data": c_a, "B: Pythia": c_b})
    for col in ["odds_ratio", "ci_low", "ci_high"]:
        t[col] = t[col].round(2)
    t["importance_C_drop"] = t.importance_C_drop.round(4)
    t["model_C"] = t.model_C.round(3)
    t["overlap_VIF"] = t.overlap_VIF.round(2)
    t["p"] = t.p.map(lambda x: "< .001" if x < 0.001 else f"{x:.3f}")
    t.to_csv(OUT, index=False)

    print(f"CONSTRAINT MODEL: four constraints in one logistic regression ({len(d)} items)\n")
    for name, c in [("A: corpus data", c_a), ("B: Pythia", c_b)]:
        print(f"{name}   (model C = {c:.3f})")
        print(t[t.model == name][["rank", "constraint", "odds_ratio", "ci_low", "ci_high", "p",
                                  "importance_C_drop"]].sort_values("rank").to_string(index=False))
        print()
    print("Overlap check (VIF; values below about 2.5 mean the predictors can be separated):")
    for k, x in v.items():
        print(f"  {LABELS[k]}: {x:.2f}")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
