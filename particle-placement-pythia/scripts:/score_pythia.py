"""score_pythia.py: Scores every sentence pair with Pythia-6.9B: the log-probability of each sentence, the preference
(log P(split) - log P(joined)), p_split and the preferred order. Score the control pairs first.

Usage: python scripts/score_pythia.py   (run on a GPU, e.g. Google Colab)
Requires: torch, transformers, pandas
"""
import argparse
import math
import time
from datetime import date
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ROOT / "data" / "processed" / "sentence_pairs.csv"
CONTROLS = ROOT / "data" / "processed" / "control_pairs.csv"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
MODEL = "EleutherAI/pythia-6.9b"
LABEL = "pythia_6.9b"
REVISION = "main"          # final checkpoint


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class Scorer:
    def __init__(self, device, dtype):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        if device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=dtype, device_map="cuda", low_cpu_mem_usage=True).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=dtype).to(device).eval()
        self.device = device
        self.bos = self.tok.eos_token_id      # end-of-text token as start
        self.pad = self.tok.eos_token_id

    @torch.no_grad()
    def sentence_logprobs(self, sentences, batch_size):
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            ids = [[self.bos] + self.tok(s, add_special_tokens=False)["input_ids"] for s in batch]
            width = max(len(x) for x in ids)
            input_ids = torch.full((len(ids), width), self.pad, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for r, x in enumerate(ids):
                input_ids[r, :len(x)] = torch.tensor(x)
                mask[r, :len(x)] = 1
            input_ids, mask = input_ids.to(self.device), mask.to(self.device)
            logits = self.model(input_ids=input_ids, attention_mask=mask).logits.float()
            logprobs = torch.log_softmax(logits[:, :-1], dim=-1)
            targets = input_ids[:, 1:]
            token_lp = logprobs.gather(2, targets.unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
            out.extend(token_lp.sum(dim=1).tolist())
        if any(math.isnan(v) for v in out):
            raise RuntimeError("Some scores are NaN. Rerun with  --dtype float32")
        return out

    def score_pairs(self, df, batch_size):
        lp_j = self.sentence_logprobs(df.joined_sentence.tolist(), batch_size)
        lp_s = self.sentence_logprobs(df.split_sentence.tolist(), batch_size)
        res = df.copy()
        res["logp_joined"] = lp_j
        res["logp_split"] = lp_s
        res["preference"] = res.logp_split - res.logp_joined
        res["p_split"] = 1 / (1 + (-res.preference).map(math.exp))
        res["pythia_choice"] = res.preference.map(lambda v: "split" if v > 0 else "joined")
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="sentences per batch; lower it if memory runs out")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=None)
    args = ap.parse_args()

    device, dtype = pick_device()
    if args.dtype:
        dtype = getattr(torch, args.dtype)
    RESULTS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    log = [f"score_pythia.py run on {date.today()}", f"Model: {MODEL} (revision {REVISION})",
           f"Device: {device}, precision: {str(dtype).replace('torch.', '')}"]
    print("\n".join(log))
    t0 = time.time()
    scorer = Scorer(device, dtype)

    ctrl = scorer.score_pairs(pd.read_csv(CONTROLS), args.batch)
    ctrl["correct_answer_given"] = ctrl.pythia_choice == ctrl.correct
    ctrl.to_csv(RESULTS / f"{LABEL}_controls.csv", index=False)
    line = (f"Control pairs: {ctrl.correct_answer_given.sum()} of {len(ctrl)} correct "
            f"({100 * ctrl.correct_answer_given.mean():.1f}%)")
    log.append(line)
    print(line)

    res = scorer.score_pairs(pd.read_csv(PAIRS), args.batch)
    res["agrees_with_human"] = res.pythia_choice == res.human_choice
    res.to_csv(RESULTS / f"{LABEL}_scores.csv", index=False)

    log.append(f"Pairs scored: {len(res)}")
    log.append(f"Time taken: {(time.time() - t0) / 60:.1f} minutes")
    (LOGS / f"score_{LABEL}_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log[-2:]))
    print(f"Results saved in results/{LABEL}_scores.csv")


if __name__ == "__main__":
    main()
