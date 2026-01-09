import os, csv, json, time, hashlib, random
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

# ========= Config =========
RAW_DIRS = ["data/raw/openmoji"]   # có thể thêm thư mục nguồn khác
INTERIM_DIR = Path("data/interim")
PROC_DIR = Path("data/processed")
META_DIR = Path("data/metadata")
OUT_SIZES = [32, 48, 64, 96, 128]
random.seed(42)

INTERIM_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)
for s in OUT_SIZES:
    (PROC_DIR / f"{s}px").mkdir(parents=True, exist_ok=True)

# ========= Utils =========
def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def to_square_rgba(img: Image.Image) -> Image.Image:
    img = img.convert("RGBA")
    w, h = img.size
    m = max(w, h)
    pad = (m - w, m - h)
    img_sq = ImageOps.expand(
        img,
        border=(pad[0]//2, pad[1]//2, pad[0]-pad[0]//2, pad[1]-pad[1]//2),
        fill=(255,255,255,0)
    )
    return img_sq

def extract_palette_simple(img: Image.Image, k=5):
    # rút màu chủ đạo đơn giản (không cài k-means để dễ chạy)
    arr = np.array(img.convert("RGBA"))
    mask = arr[:, :, 3] > 0
    rgb = arr[:, :, :3][mask].reshape(-1, 3)
    if rgb.size == 0:
        return []
    rgb_small = (rgb // 32) * 32
    uniq, counts = np.unique(rgb_small, axis=0, return_counts=True)
    order = np.argsort(-counts)
    top = uniq[order][:k]
    return top.tolist()

def estimate_outline_thickness(img: Image.Image):
    # ước lượng "thin/medium/thick" dùng Sobel; có fallback nếu thiếu scipy
    try:
        import scipy.ndimage as ndi
        gray = np.array(img.convert("L"))
        sx = ndi.sobel(gray, axis=0, mode='reflect')
        sy = ndi.sobel(gray, axis=1, mode='reflect')
        edges = np.hypot(sx, sy)
        edge_ratio = float((edges > edges.mean()*1.2).sum()) / edges.size
    except Exception:
        edge_ratio = 0.04
    if edge_ratio < 0.03: thick = "thin"
    elif edge_ratio < 0.055: thick = "medium"
    else: thick = "thick"
    return thick, round(edge_ratio, 4)

def palette_tag(palette):
    if not palette: return "neutral"
    r, g, b = palette[0]
    if r > g and r > b: return "warm"
    if b > r and b > g: return "cool"
    return "mono"

# ========= 1) Index + dedup =========
def build_index():
    rows, seen = [], {}
    for src in RAW_DIRS:
        p = Path(src)
        if not p.exists():
            print("[WARN] Missing source:", src); continue
        for fn in p.glob("**/*"):
            if not fn.is_file(): continue
            if fn.suffix.lower() not in [".png", ".jpg", ".jpeg"]: continue
            h = sha256_path(fn)
            if h in seen:
                rows.append([seen[h], str(fn), h, "DUP"])
            else:
                fid = h[:16]
                seen[h] = fid
                rows.append([fid, str(fn), h, "OK"])
    with open(META_DIR / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file_id","path","sha256","status"]); w.writerows(rows)
    print(f"[OK] index.csv → {len(rows)} rows, unique ≈ {len({r[0] for r in rows})}")

# ========= 2) Normalize + multi-size =========
def normalize_and_resize(limit=500):
    saved = 0
    index = list(csv.DictReader(open(META_DIR / "index.csv", encoding="utf-8")))
    for row in index:
        if row["status"] != "OK":
            continue
        src = Path(row["path"])
        try:
            img = Image.open(src)
            img = to_square_rgba(img)
            base = img.resize((128, 128), Image.LANCZOS)
            base.save(INTERIM_DIR / f"{row['file_id']}_128.png")
            for s in OUT_SIZES:
                out = base if s == 128 else base.resize((s, s), Image.LANCZOS)
                out.save(PROC_DIR / f"{s}px" / f"{row['file_id']}.png")
            saved += 1
            if saved % 100 == 0:
                print(f"[norm] saved {saved} images…")
            if saved >= limit:
                print(f"[OK] normalized: {saved} (LIMIT reached)")
                break
        except Exception as e:
            print("[skip]", src, "→", e)
    else:
        print(f"[OK] normalized: {saved}")

def build_attributes():
    attr_path = META_DIR / "attributes.jsonl"
    with open(attr_path, "w", encoding="utf-8") as fw:
        for fn in (PROC_DIR / "128px").glob("*.png"):
            fid = fn.stem
            img = Image.open(fn)
            pal = extract_palette_simple(img, k=5)
            thick, edge_ratio = estimate_outline_thickness(img)
            rec = {
                "file_id": fid,
                "style": {"flat": True, "pixel": False, "gradient": False},
                "palette_rgb": pal,
                "palette_tag": palette_tag(pal),
                "outline_thickness": thick,
                "outline_edge_ratio": edge_ratio,
                "corner_round": "auto",
                "source": "openmoji",
                "license": "open-source (see repo)"
            }
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[OK] attributes.jsonl")

def build_prompts():
    attrs = [json.loads(l) for l in open(META_DIR / "attributes.jsonl", encoding="utf-8")]
    with open(META_DIR / "prompts.jsonl", "w", encoding="utf-8") as fw:
        for a in attrs:
            style = "flat"
            pal = a["palette_tag"]
            thick = a["outline_thickness"]
            prompt = f"{style} emoji, {pal} palette, {thick} outline, high-contrast, clean edges"
            rec = {
                "file_id": a["file_id"],
                "prompt": prompt,
                "attributes": {
                    "object": None, "emotion": None, "props": [],
                    "style": a["style"], "palette_tag": pal,
                    "outline_thickness": thick, "corner_round": a["corner_round"]
                }
            }
            fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[OK] prompts.jsonl")

def split_dataset():
    recs = [json.loads(l) for l in open(META_DIR / "prompts.jsonl", encoding="utf-8")]
    fids = [r["file_id"] for r in recs]
    random.shuffle(fids)
    n = len(fids)
    split = {
        "train": fids[:int(0.8 * n)],
        "val": fids[int(0.8 * n):int(0.9 * n)],
        "test": fids[int(0.9 * n):]
    }
    json.dump(split, open(META_DIR / "splits.json", "w"), indent=2)
    print("[OK] splits.json →", {k: len(v) for k, v in split.items()})

def qc_quick():
    issues = []
    for s in OUT_SIZES:
        d = PROC_DIR / f"{s}px"
        for fn in d.glob("*.png"):
            try:
                im = Image.open(fn)
                if im.size != (s, s):
                    issues.append((str(fn), "bad_size"))
                if im.mode != "RGBA":
                    issues.append((str(fn), "not_rgba"))
            except Exception:
                issues.append((str(fn), "corrupted"))
    with open(META_DIR / "qc_issues.txt", "w") as f:
        for it in issues:
            f.write(str(it) + "\n")
    print("[OK] QC →", len(issues), "issues (see data/metadata/qc_issues.txt)")

def main():
    build_index()
    normalize_and_resize(limit=500)   # chạy nhỏ gọn 500 ảnh
    build_attributes()
    build_prompts()
    split_dataset()
    qc_quick()
    print(
        "\nDONE (subset 500).\n"
        "Images: data/processed/{32,48,64,96,128}px/<file_id>.png\n"
        "Meta:   data/metadata/index.csv, attributes.jsonl, prompts.jsonl, splits.json\n"
    )

if __name__ == "__main__":
    main()
