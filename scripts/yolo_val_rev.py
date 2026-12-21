"""Per-class validation metrics of the structural-element detectors (Buildings revision, R1-5.3 / R2-6)."""
import json, sys
from ultralytics import YOLO
out = {}
for name, w, sz in (("str_768_e50", "runs/segment/v2v_runs/str_e50/weights/best.pt", 768),
                    ("str_1024_e50", "runs/segment/v2v_runs/str_yolov8n-seg_1024_e50/weights/best.pt", 1024)):
    m = YOLO(w)
    r = m.val(data="data/v2v/coco_str/data.yaml", imgsz=sz, batch=8, device="cpu", workers=0, split="val",
              plots=False, verbose=False, project="/tmp/yolo_val_rev", name=name, exist_ok=True)
    names = r.names
    def per(res):
        d = {}
        for j, c in enumerate(res.ap_class_index):
            p, rc = float(res.p[j]), float(res.r[j])
            d[names[int(c)]] = {"P": round(p, 3), "R": round(rc, 3), "F1": round(2 * p * rc / (p + rc), 3) if p + rc else 0,
                                "mAP50": round(float(res.ap50[j]), 3), "mAP50_95": round(float(res.ap[j]), 3)}
        d["all"] = {"P": round(float(res.mp), 3), "R": round(float(res.mr), 3), "mAP50": round(float(res.map50), 3),
                    "mAP50_95": round(float(res.map), 3)}
        return d
    out[name] = {"weights": w, "imgsz": sz, "box": per(r.box), "mask": per(r.seg)}
    print(name, json.dumps(out[name], ensure_ascii=False), flush=True)
json.dump(out, open("results_rev/yolo_str_val.json", "w"), ensure_ascii=False, indent=1)
