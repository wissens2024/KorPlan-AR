# -*- coding: utf-8 -*-
"""Training-token count of K and RK (compute caveat for the efficiency claim).

Counts tokens per training epoch from the token files the runs used, and checks the sequence
counts against the training logs ("[data] N seqs"; sequences over max_len are dropped, not cut).
Writes results_rev/compute_tokens.json.  Token passes are a proxy for compute (same 77.6M model).
"""
import json, re, statistics as st

R_EPOCHS = 80                       # korplan_ar_r_roomperm_seed42_ep80 = pretraining base of RK
FILES = {"rplan": ("data/staging/tokens_rplan/train.jsonl", "logs_ar_r_roomperm_seed42.log"),
         "korean": ("data/staging/tokens_korean_gated_grouped/train.jsonl", "results_rev/logs/tK42.log")}

out = {}
for k, (p, log) in FILES.items():
    n = [len(json.loads(l)["tokens"]) for l in open(p)]
    m = re.search(r"\[data\] (\d+) seqs", open(log, errors="ignore").read())
    logged = int(m.group(1)) if m else None
    assert logged == len(n), f"{k}: log {logged} vs file {len(n)}"
    out[k] = {"file": p, "log": log, "seqs": len(n), "seqs_in_log": logged,
              "mean_tokens": round(st.mean(n), 1), "tokens_per_epoch": sum(n)}

r, ko = out["rplan"]["tokens_per_epoch"], out["korean"]["tokens_per_epoch"]
pre = r * R_EPOCHS
runs = {"K_ep100": 100 * ko, "K_ep300": 300 * ko,
        "RK_ft100": pre + 100 * ko, "RK_ft300": pre + 300 * ko}
out["r_epochs"] = R_EPOCHS
out["pretrain_tokens"] = pre
out["run_tokens"] = runs
out["ratio"] = {"RK_ft100_over_K_ep300": round(runs["RK_ft100"] / runs["K_ep300"], 2),
                "RK_ft300_over_K_ep300": round(runs["RK_ft300"] / runs["K_ep300"], 2),
                "RK_ft100_over_K_ep100": round(runs["RK_ft100"] / runs["K_ep100"], 2)}
json.dump(out, open("results_rev/compute_tokens.json", "w"), indent=1)
print(json.dumps(out, indent=1))
