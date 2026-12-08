"""compare_pile_pythia.py: the model's preferences to the Pile counts exposure bands, input split share and input
majority and the within-combination sign tests for never-seen wordings.

Requires: pandas, numpy
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HP = ROOT / "results" / "human_vs_pythia" / "tokens_full.csv"
PILE = ROOT / "data" / "processed" / "pile_per_token.csv"
OUT = ROOT / "results" / "pile_vs_pythia"
MIN_HITS = 10                       # minimum exposure for share and majority
BANDS = ["0 (never seen)", "1-9", "10-99", "100-999", "1000+"]
lines = []


def say(t=""):
    print(t)
    lines.append(str(t))


def pct(x):
    return round(100 * float(x), 1)


def fmt_p(p):
    return "< .001" if p < 0.001 else f"{p:.3f}"


def save(df, name, title):
    df.to_csv(OUT / f"{name}.csv", index=False)
    say(f"\n{title}")
    say(df.to_string(index=False))


def binom_p(k, n):
    probs = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return min(1.0, sum(q for q in probs if q <= probs[k] * (1 + 1e-7)))


def spearman(x, y):
    rx, ry = pd.Series(list(x)).rank(), pd.Series(list(y)).rank()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return rho, math.erfc(abs(rho) * math.sqrt(len(rx) - 1) / math.sqrt(2))


def load():
    d = pd.read_csv(HP)
    p = pd.read_csv(PILE)[["TokenID", "exact_joined", "exact_split"]]
    d = d.merge(p, on="TokenID", how="left")
    d["exposure"] = d.exact_joined + d.exact_split
    d["exposure_band"] = pd.cut(d.exposure, [-1, 0, 9, 99, 999, float("inf")], labels=BANDS).astype(str)
    enough = d.exposure >= MIN_HITS
    d["input_split_share"] = (d.exact_split / d.exposure).where(enough)
    d["input_majority"] = np.where(enough, np.where(d.input_split_share >= 0.5, "split", "joined"), "")   # ties: split
    d["human_choice"] = np.where(d.human_split == 1, "split", "joined")
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    say(f"Tokens: {len(d)}; exact wording seen at least once: {int((d.exposure > 0).sum())}; "
        f"seen >= {MIN_HITS} times: {int((d.exposure >= MIN_HITS).sum())}; never seen: {int((d.exposure == 0).sum())}")

    rows = []
    for b in BANDS:
        g = d[d.exposure_band == b]
        m = g[g.input_majority != ""]
        rows.append({"exposure_band": b, "tokens": len(g),
                     "agreement_pythia_human_%": pct(g.agrees_with_human.mean()),
                     "pythia_follows_input_majority_%": pct((m.pythia_choice == m.input_majority).mean()) if len(m) else "",
                     "speakers_follow_input_majority_%": pct((m.human_choice == m.input_majority).mean()) if len(m) else ""})
    save(pd.DataFrame(rows), "P1a_exposure",
         f"P1a EXPOSURE: agreement and input-majority match by exposure band (majority from {MIN_HITS} hits)")

    s = d[d.exposure >= MIN_HITS]
    r_p, p_p = spearman(s.p_split, s.input_split_share)
    r_h, p_h = spearman(s.human_split, s.input_split_share)
    corr = pd.DataFrame([
        {"comparison": "Pythia p_split vs. input split share", "tokens": len(s), "spearman_rho": round(r_p, 2), "p": fmt_p(p_p)},
        {"comparison": "speaker's choice (split = 1) vs. input split share", "tokens": len(s), "spearman_rho": round(r_h, 2), "p": fmt_p(p_h)},
    ])
    save(corr, "P1b_input_correlation", f"P1b INPUT CORRELATION (exact wording >= {MIN_HITS} times)")

    nv = d[d.exposure == 0]

    def within(column, a, b, label):
        res = {}
        for who, col in [("pythia", "preference"), ("human", "human_split")]:
            k = n = 0
            for _, g in nv.groupby("VerbPart"):
                x, y = g[g[column] == a][col], g[g[column] == b][col]
                if len(x) >= 2 and len(y) >= 2 and x.mean() != y.mean():
                    n += 1
                    k += int(x.mean() > y.mean())
            res[who] = (k, n)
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
    save(wt, "P2b_never_seen_within_verb",
         f"P2b NEVER-SEEN WORDINGS ({len(nv)} tokens), WITHIN THE SAME COMBINATION")

    keep = ["TokenID", "VerbPart", "VerbForm", "Particle", "DirObject", "human_choice", "pythia_choice", "p_split",
            "preference", "agrees_with_human", "exact_joined", "exact_split", "exposure", "exposure_band",
            "input_split_share", "input_majority", "length_group", "DirObjDefiniteness",
            "DirObjConcreteness", "Semantics"]
    d[keep].to_csv(OUT / "tokens_with_pile.csv", index=False)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nAll tables and summary.txt saved in {OUT}")


if __name__ == "__main__":
    main()
