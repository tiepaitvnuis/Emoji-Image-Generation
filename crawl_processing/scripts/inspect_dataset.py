import json, random
from pathlib import Path
from PIL import Image

# ======== ĐƯỜNG DẪN QUAN TRỌNG ========
IMAGES_ROOT = Path(r"data\mini\processed")   # ảnh theo size
META_ROOT   = Path(r"data\mini\metadata")    # metadata .json/.jsonl

# 1) Đọc splits
splits = json.loads((META_ROOT / "splits.json").read_text(encoding="utf-8"))

# 2) Chọn prompts (nếu có prompts_labeled.jsonl thì ưu tiên)
p_prompts = META_ROOT / "prompts_labeled.jsonl"
if not p_prompts.exists():
    p_prompts = META_ROOT / "prompts.jsonl"

# 3) Tạo map file_id -> prompt/attributes
records = {}
with open(p_prompts, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            obj = json.loads(line)
            records[obj["file_id"]] = obj

# 4) Lấy 5 mẫu từ split train ở size 64px
size = 64
ids = splits["train"][:]
random.shuffle(ids)
for fid in ids[:5]:
    img_path = IMAGES_ROOT / f"{size}px" / f"{fid}.png"
    prompt = records[fid]["prompt"]
    assert img_path.exists(), f"Missing image: {img_path}"
    print(img_path, "->", prompt)

# 5) Mở thử 1 ảnh
Image.open(IMAGES_ROOT / f"{size}px" / f"{ids[0]}.png").show()
print("OK: dataset paths are correct.")
