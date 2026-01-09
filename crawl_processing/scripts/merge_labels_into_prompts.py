import json
from pathlib import Path

ROOT = Path(".")
META_MINI = ROOT / "data" / "mini" / "metadata"
P_PROMPTS = META_MINI / "prompts.jsonl"           # nguồn gốc
P_LABELS  = ROOT / "data" / "metadata" / "labels_human.jsonl"   # nhãn người
P_OUT     = META_MINI / "prompts_labeled.jsonl"   # file đích

# đọc nhãn
labels = {}
if not P_LABELS.exists():
    raise SystemExit("Chưa có data/metadata/labels_human.jsonl")
with open(P_LABELS, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line: continue
        o = json.loads(line)
        labels[o["file_id"]] = {
            "object": o.get("object"),
            "emotion": o.get("emotion"),
            "props": o.get("props", [])
        }

# đọc prompts và cập nhật
updated = 0
with open(P_PROMPTS, encoding="utf-8") as fr, open(P_OUT, "w", encoding="utf-8") as fw:
    for line in fr:
        rec = json.loads(line)
        fid = rec["file_id"]
        if fid in labels:
            lab = labels[fid]
            # cập nhật attributes
            rec["attributes"]["object"] = lab["object"]
            rec["attributes"]["emotion"] = lab["emotion"]
            rec["attributes"]["props"] = lab["props"]
            # cập nhật prompt text
            style = "flat" if rec["attributes"]["style"]["flat"] else \
                    ("pixel" if rec["attributes"]["style"]["pixel"] else "gradient")
            pal   = rec["attributes"]["palette_tag"]
            thick = rec["attributes"]["outline_thickness"]
            extra = (", " + ", ".join(lab["props"])) if lab["props"] else ""
            rec["prompt"] = f"{style} emoji of a {lab['emotion']} {lab['object']}{extra}, {pal} palette, {thick} outline, high-contrast, clean edges"
            updated += 1
        fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"Done. Updated {updated} records → {P_OUT}")
