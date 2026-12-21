# -*- coding: utf-8 -*-
"""Record the Ultralytics version and settings stored in the two detector checkpoints of Appendix B -> results_rev/detector_versions_rev.json."""
import json, re, subprocess, yaml
RUNS = {"1024": "runs/segment/v2v_runs/str_yolov8n-seg_1024_e50", "768": "runs/segment/v2v_runs/str_e50"}
out = {}
for k, d in RUNS.items():
    pk = subprocess.run(["unzip", "-p", d + "/weights/best.pt", "*/data.pkl"], capture_output=True).stdout
    strs = re.findall(rb"[\x20-\x7e]{4,}", pk)
    ver = next((s.decode() for i, s in enumerate(strs) if strs[i - 1].startswith(b"version") and re.match(rb"^8\.\d+\.\d+", s)), None)
    ver = re.match(r"^\d+\.\d+\.\d+", ver).group(0) if ver else None
    a = yaml.safe_load(open(d + "/args.yaml"))
    out[k] = {"run": d, "ultralytics_version": ver, "model": a.get("model"), "imgsz": a.get("imgsz"), "epochs": a.get("epochs"), "batch": a.get("batch"), "seed": a.get("seed")}
json.dump(out, open("results_rev/detector_versions_rev.json", "w"), indent=1)
print(json.dumps(out, indent=1))
