"""pile_counts.py: building the working set and counts each token's exact wording in the Pile, in both orders,
with the Infini-gram API.

Requires: pandas, requests
"""
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "particle_verbs_short.csv"
OUT = ROOT / "data" / "processed"
LOGS = ROOT / "logs"

API_URL = "https://api.infini-gram.io/"
PILE_INDEX = "v4_piletrain_llama"     # Pile training set
VARIETIES = ["GB", "IE", "CA", "NZ"]
SECONDS_BETWEEN_QUERIES = 0.4

LEMMA_CORRECTIONS = {"spat": "spit", "cordoned": "cordon"}      # miscoded lemmas


def build_working_set(log):
    df = pd.read_csv(RAW)
    log.append(f"Raw dataset: {len(df)} tokens")

    df = df[df.Variety.isin(VARIETIES)]
    log.append(f"Kept varieties {VARIETIES}: {len(df)} tokens")

    df = df[df.DirectionalPP == "no"]
    log.append(f"Removed tokens followed by a directional PP: {len(df)} tokens")

    df = df[(df.DirObjExprType != "vp") & df.DirObjHead.notna()]
    log.append(f"Removed gerund objects and objects without a head: {len(df)} tokens")

    df = df.copy()
    df["Verb"] = df.Verb.str.lower().str.strip()
    df["Particle"] = df.Particle.str.lower().str.strip()
    df["VerbForm"] = df.VerbForm.str.lower().str.strip()

    for wrong, right in LEMMA_CORRECTIONS.items():
        n = int((df.Verb == wrong).sum())
        if n:
            df.loc[df.Verb == wrong, "Verb"] = right
            log.append(f"Corrected verb lemma '{wrong}' -> '{right}' ({n} token)")
    df["VerbPart"] = df.Verb + " " + df.Particle

    has_quotes = df.DirObject.str.contains('"')
    df["DirObject"] = (df.DirObject.str.replace('"', "", regex=False)
                       .str.split().str.join(" "))
    log.append(f"Removed stray quotation marks from {int(has_quotes.sum())} object(s)")
    return df


def build_queries(ws):
    rows = []
    for t in ws.itertuples():
        rows.append({"TokenID": t.TokenID, "VerbPart": t.VerbPart, "order": "joined",
                     "query": f"{t.VerbForm} {t.Particle} {t.DirObject}"})
        rows.append({"TokenID": t.TokenID, "VerbPart": t.VerbPart, "order": "split",
                     "query": f"{t.VerbForm} {t.DirObject} {t.Particle}"})
    return pd.DataFrame(rows)


class PileCounter:

    def __init__(self, cache_file):
        self.cache_file = cache_file
        self.cache = {}
        if cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.cache[rec["query"]] = rec["count"]

    def count(self, query):
        if query in self.cache:
            return self.cache[query]
        payload = {"index": PILE_INDEX, "query_type": "count", "query": query}
        for attempt in range(5):
            try:
                result = requests.post(API_URL, json=payload, timeout=60).json()
                if "error" in result or "count" not in result:
                    raise RuntimeError(result)
                n = int(result["count"])
                break
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"Gave up on query '{query}': {e}")
                time.sleep(5 * (attempt + 1))
        self.cache[query] = n
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"query": query, "count": n, "index": PILE_INDEX,
                                "date": str(date.today())}) + "\n")
        time.sleep(SECONDS_BETWEEN_QUERIES)
        return n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log = [f"pile_counts.py run on {date.today()}, index {PILE_INDEX}"]

    ws = build_working_set(log)
    ws.to_csv(OUT / "working_set.csv", index=False)

    q = build_queries(ws)
    q.to_csv(OUT / "pile_queries.csv", index=False)
    log.append(f"Search strings: {len(q)} ({len(ws)} tokens x 2 orders)")

    counter = PileCounter(OUT / "pile_cache.jsonl")
    todo = q["query"].unique()
    for i, s in enumerate(todo, 1):
        counter.count(s)
        if i % 1000 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} done")
    q["count"] = q["query"].map(counter.cache)

    per_token = q.pivot_table(index="TokenID", columns="order", values="count", aggfunc="sum")
    per_token = per_token.reindex(columns=["joined", "split"])
    per_token.columns = ["exact_joined", "exact_split"]
    per_token = per_token.astype(int)
    per_token = ws[["TokenID", "VerbPart"]].merge(per_token, on="TokenID", how="left")
    per_token.to_csv(OUT / "pile_per_token.csv", index=False)

    (LOGS / "pile_counts_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
