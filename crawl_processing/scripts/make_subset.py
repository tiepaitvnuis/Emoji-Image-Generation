import csv, json, random, shutil
from pathlib import Path

# ----- cấu hình -----
random.seed(42)          # đổi số này để bốc ngẫu nhiên khác
N = 500                  # số ảnh muốn lấy
SIZES = [32, 48, 64, 96, 128]

ROOT = Path(".")
PROC = ROOT / "data" / "processed"
META = ROOT / "data" / "metadata"
OUT_ROOT = ROOT / "data" / "mini"
OUT_PROC = OUT_ROOT / "processed"
OUT_META = OUT_ROOT / "metadata"

# ----- lấy danh sách file_id đã xử lý sẵn (nhìn ở 128px) -----
ids_128 = sorted([p.stem for p in (PROC / "128px").glob("*.png")])
if not ids_128:
    raise SystemExit("Chưa thấy ảnh ở data/processed/128px. Hãy chạy run_all.py trước.")
random.shuffle(ids_128)
keep = set(ids_128[:N])

# ----- tạo thư mục đích -----
for s in SIZES:
    (OUT_PROC / f"{s}px").mkdir(parents=True, exist_ok=True)
OUT_META.mkdir(parents=True, exist_ok=True)

# ----- chép ảnh theo từng size -----
for s in SIZES:
    src_dir = PROC / f"{s}px"
    dst_dir = OUT_PROC / f"{s}px"
    for fid in keep:
        src = src_dir / f"{fid}.png"
        if src.exists():
            shutil.copy2(src, dst_dir / src.name)

# ----- lọc attributes.jsonl và prompts.jsonl -----
def filter_jsonl(src_path, dst_path, key="file_id"):
    with open(src_path, encoding="utf-8") as fr, open(dst_path, "w", encoding="utf-8") as fw:
        for line in fr:
            try:
                obj = json.loads(line)
                if obj.get(key) in keep:
                    fw.write(json.dumps(obj, ensure_ascii=False) + "\n")
            except json.JSONDecodeError:
                continue

filter_jsonl(META / "attributes.jsonl", OUT_META / "attributes.jsonl")
filter_jsonl(META / "prompts.jsonl", OUT_META / "prompts.jsonl")

# ----- tạo splits 80/10/10 cho subset -----
keep_list = list(keep)
random.shuffle(keep_list)
n = len(keep_list)
splits = {
    "train": keep_list[:int(0.8*n)],
    "val":   keep_list[int(0.8*n):int(0.9*n)],
    "test":  keep_list[int(0.9*n):]
}
with open(OUT_META / "splits.json", "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=2, ensure_ascii=False)

print("Mini subset ready at data/mini")
print("Counts:", {k: len(v) for k,v in splits.items()})
