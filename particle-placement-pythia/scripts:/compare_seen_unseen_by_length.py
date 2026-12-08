"""compare_seen_unseen_by_length.py: comparinf seen and never-seen wordings within the same object lengh group.

Requires: pandas
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "pile_vs_pythia" / "tokens_with_pile.csv"
OUT = SRC.parent / "P5_seen_vs_unseen_by_length.csv"
LENGTHS = ["1 word", "2 words", "3 words", "4-5 words", "6 words"]


def pct(x):
    return round(100 * float(x), 1)


def main():
    d = pd.read_csv(SRC)
    d["speaker_split"] = (d.human_choice == "split").astype(int)
    d["wording_in_pile"] = (d.exposure > 0).map({False: "never seen", True: "seen"})
    rows = []
    for length in LENGTHS:
        for seen in ["seen", "never seen"]:
            g = d[(d.length_group == length) & (d.wording_in_pile == seen)]
            s = g.speaker_split.mean()
            p = g.p_split.mean()
            rows.append({"object_length": length, "wording_in_pile": seen, "tokens": len(g),
                         "speakers_split_%": pct(s), "pythia_mean_share_split_%": pct(p),
                         "pythia_minus_speakers": round(pct(p) - pct(s), 1),
                         "agreement_%": pct(g.agrees_with_human.mean())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT, index=False)
    print(f"P5 SEEN vs. NEVER-SEEN WORDINGS, WITHIN THE SAME OBJECT LENGTH ({len(d)} tokens)")
    print(t.to_string(index=False))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
