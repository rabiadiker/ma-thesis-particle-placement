"""compare_human_pythia.py: main comparison control pairs, agreement
and baselines verb-particle combinations, verb correlation and within-combination sign tests.

Usage: python scripts/compare_human_pythia.py
Requires: pandas, numpy
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data" / "processed" / "working_set.csv"
SCORES = ROOT / "results" / "pythia_6.9b_scores.csv"
CONTROLS = ROOT / "results" / "pythia_6.9b_controls.csv"
OUT = ROOT / "results" / "human_vs_pythia"
MIN_TOKENS = 5                     # combinations in the verb correlation

EXCLUDE = {
    4406: "coding error in the source data: combination 'help out', but verb form 'block'",
}
lines = []


def say(t=""):
    print(t)
    lines.append(str(t))


def pct(x):
    return round(100 * float(x), 1)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def binom_p(k, n):
    probs = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return min(1.0, sum(q for q in probs if q <= probs[k] * (1 + 1e-7)))


def spearman(x, y):
    rx, ry = pd.Series(list(x)).rank(), pd.Series(list(y)).rank()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return rho, math.erfc(abs(rho) * math.sqrt(len(rx) - 1) / math.sqrt(2))


def fmt_p(p):
    return "< .001" if p < 0.001 else f"{p:.3f}"


def save(df, name, title):
    df.to_csv(OUT / f"{name}.csv", index=False)
    say(f"\n{title}")
    say(df.to_string(index=False))


def load():
    ws = pd.read_csv(WS)
    sc = pd.read_csv(SCORES)
    ws = ws[~ws.TokenID.isin(EXCLUDE)]
    d = ws.merge(sc[["TokenID", "form_type", "joined_sentence", "split_sentence", "logp_joined", "logp_split",
                     "preference", "p_split", "pythia_choice", "agrees_with_human"]], on="TokenID")
    d["human_split"] = (d.Response == "Split").astype(int)
    d["pythia_split"] = (d.pythia_choice == "split").astype(int)
    d["length_group"] = pd.cut(d.DirObjWordLength, [0, 1, 2, 3, 5, 6],
                               labels=["1 word", "2 words", "3 words", "4-5 words", "6 words"]).astype(str)
    d["length_short_long"] = np.where(d.DirObjWordLength <= 2, "short (1-2 words)", "long (3-6 words)")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    n_ws = len(pd.read_csv(WS))
    say(f"Working set: {n_ws} tokens; left out: {len(EXCLUDE)}; compared: {len(d)}")
    for tid, why in EXCLUDE.items():
        say(f"   left out token {tid}: {why}")
    d.to_csv(OUT / "tokens_full.csv", index=False)

    c = pd.read_csv(CONTROLS)
    c = c[c.control_type == "pronoun"]
    ct = pd.DataFrame([{"control_type": "pronoun", "pairs": len(c), "correct": int(c.correct_answer_given.sum()),
                        "correct_%": pct(c.correct_answer_given.mean())}])
    save(ct, "00_controls", "00 CONTROL PAIRS (pronoun objects: split is correct)")

    n = len(d)
    k = int(d.agrees_with_human.sum())
    lo, hi = wilson(k, n)
    s_sum = d.groupby("VerbPart").human_split.transform("sum") - d.human_split       # leave-one-out
    s_n = d.groupby("VerbPart").human_split.transform("size") - 1
    loo = np.where((s_n > 0) & (s_sum / s_n.replace(0, np.nan) > 0.5), 1, 0)       # joined on ties
    ov = pd.DataFrame([
        {"measure": "tokens", "value": n},
        {"measure": "verb-particle combinations", "value": d.VerbPart.nunique()},
        {"measure": "humans split (%)", "value": pct(d.human_split.mean())},
        {"measure": "Pythia prefers split (%)", "value": pct(d.pythia_split.mean())},
        {"measure": "agreement Pythia-human (%)", "value": pct(k / n)},
        {"measure": "agreement 95% CI", "value": f"{lo}-{hi}"},
        {"measure": "baseline: always joined (%)", "value": pct((d.human_split == 0).mean())},
        {"measure": "baseline: other tokens of the same verb, majority (%)", "value": pct((loo == d.human_split).mean())},
        {"measure": "baseline: short object split, long joined (%)",
         "value": pct(((d.DirObjWordLength <= 2).astype(int) == d.human_split).mean())},
    ])
    save(ov, "01_overview", "01 OVERVIEW")

    pv = (d.groupby("VerbPart")
            .agg(tokens=("TokenID", "size"), human_split_pct=("human_split", "mean"),
                 pythia_mean_p_split_pct=("p_split", "mean"))
            .reset_index())
    for col in ["human_split_pct", "pythia_mean_p_split_pct"]:
        pv[col] = (100 * pv[col]).round(1)
    pv = pv.sort_values("tokens", ascending=False)
    pv.to_csv(OUT / "04_combinations.csv", index=False)
    say(f"\n04 VERB-PARTICLE COMBINATIONS: {len(pv)} in 04_combinations.csv")

    s = pv[pv.tokens >= MIN_TOKENS]
    rho, p = spearman(s.human_split_pct, s.pythia_mean_p_split_pct)
    corr = pd.DataFrame([{"min_tokens_per_verb": MIN_TOKENS, "combinations": len(s),
                          "tokens_covered": int(s.tokens.sum()), "spearman_rho": round(rho, 2), "p": fmt_p(p)}])
    save(corr, "05_verb_correlation",
         "05 VERB CORRELATION (human split % vs. Pythia mean p_split, per combination)")

    def within(column, a, b, label):
        res = {}
        for who, col in [("pythia", "preference"), ("human", "human_split")]:
            n_pred = n_tot = 0
            for _, g in d.groupby("VerbPart"):
                x, y = g[g[column] == a][col], g[g[column] == b][col]
                if len(x) >= 2 and len(y) >= 2 and x.mean() != y.mean():
                    n_tot += 1
                    n_pred += int(x.mean() > y.mean())
            res[who] = (n_pred, n_tot)
        out = {"factor": label, "prediction": f"{a} more split than {b}"}
        for who in ["pythia", "human"]:
            k, n = res[who]
            out[f"{who}_verbs"] = f"{k} of {n}"
            out[f"{who}_%"] = pct(k / n)
            out[f"{who}_p"] = fmt_p(binom_p(k, n))
        return out

    wt = pd.DataFrame([
        within("length_short_long", "short (1-2 words)", "long (3-6 words)", "object length"),
        within("DirObjDefiniteness", "def", "indef", "definiteness"),
        within("DirObjConcreteness", "Concrete", "Nonconcrete", "concreteness"),
        within("Semantics", "compositional", "non-compositional", "compositionality"),
    ])
    save(wt, "10_within_verb",
         "10 WITHIN THE SAME COMBINATION (>= 2 tokens on both sides; sign test against 50%)")

    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nAll tables and summary.txt saved in {OUT}")


if __name__ == "__main__":
    main()
