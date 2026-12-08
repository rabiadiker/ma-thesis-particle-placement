"""build_pairs.py: building sentence pairs.

Usage: python scripts/build_pairs.py
Requires: pandas, lemminflect
"""
from datetime import date
from pathlib import Path

import pandas as pd
from lemminflect import getAllInflections

ROOT = Path(__file__).resolve().parent.parent
WORKING_SET = ROOT / "data" / "processed" / "working_set.csv"
OUT = ROOT / "data" / "processed"
LOGS = ROOT / "logs"

FRAMES = {
    "base": "They will",
    "s_form": "She",
    "ing": "They were",
    "past": "They",
    "participle": "They had",
}


def form_type(verb, form):
    infl = {tag: {v.lower() for v in vs} for tag, vs in getAllInflections(verb, upos="VERB").items()}
    if form == verb or form in infl.get("VB", set()):
        return "base"
    if form in infl.get("VBZ", set()) or (form.endswith("s") and not form.endswith("ss")):
        return "s_form"
    if form.endswith("ing"):
        return "ing"
    if form in infl.get("VBD", set()):
        return "past"
    if form in infl.get("VBN", set()):
        return "participle"
    if form.endswith("ed"):
        return "past"
    return "base"


def main():
    ws = pd.read_csv(WORKING_SET)
    log = [f"build_pairs.py run on {date.today()}", f"Tokens read: {len(ws)}"]

    rows = []
    for t in ws.itertuples():
        ftype = form_type(t.Verb, t.VerbForm)
        frame = FRAMES[ftype]
        obj = t.DirObject.strip()
        rows.append({
            "TokenID": t.TokenID, "VerbPart": t.VerbPart, "form_type": ftype,
            "human_choice": "split" if t.Response == "Split" else "joined",
            "joined_sentence": f"{frame} {t.VerbForm} {t.Particle} {obj}.",
            "split_sentence": f"{frame} {t.VerbForm} {obj} {t.Particle}.",
        })
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "sentence_pairs.csv", index=False)
    log.append(f"Sentence pairs written: {len(pairs)}")
    log.append("Verb form types: " + ", ".join(f"{k} {v}" for k, v in pairs.form_type.value_counts().items()))

    ctrl = []
    for vp, g in ws.groupby("VerbPart"):
        verb, prt = vp.split()
        past = sorted(getAllInflections(verb, upos="VERB").get("VBD", (verb + "ed",)))[0]
        ctrl.append({"control_type": "pronoun", "item": vp, "correct": "split",
                     "joined_sentence": f"They {past} {prt} it.",
                     "split_sentence": f"They {past} it {prt}."})
    ctrl = pd.DataFrame(ctrl)
    ctrl.to_csv(OUT / "control_pairs.csv", index=False)
    log.append(f"Control pairs written: {len(ctrl)}")

    LOGS.mkdir(exist_ok=True)
    (LOGS / "build_pairs_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
