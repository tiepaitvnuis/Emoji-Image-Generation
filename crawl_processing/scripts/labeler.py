import json, random
from pathlib import Path
from PIL import Image

ROOT = Path(".")
IMG = ROOT/"data/mini/processed/128px"
META_MINI = ROOT/"data/mini/metadata"
OUT_PATH = ROOT/"data/metadata/labels_human.jsonl"   # lưu chung để dùng lại sau

N = 10                # số mẫu muốn gán nhãn
SEED = 42
random.seed(SEED)

# 1) lấy danh sách file_id hiện có
ids = [p.stem for p in IMG.glob("*.png")]
if len(ids) == 0:
    raise SystemExit("Không thấy ảnh trong data/mini/processed/128px")

# 2) đọc nhãn đã có để không ghi đè
done = set()
if OUT_PATH.exists():
    for line in open(OUT_PATH, encoding="utf-8"):
        if line.strip():
            try:
                done.add(json.loads(line)["file_id"])
            except:
                pass

# 3) chọn ngẫu nhiên các id chưa gán nhãn
candidates = [i for i in ids if i not in done]
random.shuffle(candidates)
pick = candidates[:N]

print(f"Gán nhãn {len(pick)} ảnh. Lưu vào {OUT_PATH}\n")
print("Hướng dẫn nhanh:")
print("- object: ví dụ smiley, cat, robot, heart, pizza, rocket, phone ...")
print("- emotion: happy, sad, angry, surprised, neutral, sleepy ...")
print("- props: danh sách ngắn, ví dụ ['sparkles'], ['hat','sunglasses'] hoặc []")
print("- nhập trống = giữ 'neutral' & props rỗng; 's' = skip, 'q' = quit\n")

out = open(OUT_PATH, "a", encoding="utf-8")

for k, fid in enumerate(pick, 1):
    path = IMG/f"{fid}.png"
    try:
        Image.open(path).show()  # mở bằng viewer mặc định
    except Exception as e:
        print("[skip open]", path, e)

    print(f"[{k}/{len(pick)}] file_id = {fid}")
    obj = input("object     (vd: smiley/cat/robot/heart...): ").strip()
    if obj.lower() == "q": break
    if obj.lower() == "s": 
        print("→ skip\n"); 
        continue
    if not obj: obj = "emoji"  # mặc định

    emo = input("emotion    (happy/sad/angry/surprised/neutral/sleepy ...): ").strip()
    if emo.lower() == "q": break
    if emo.lower() == "s":
        print("→ skip\n"); 
        continue
    if not emo: emo = "neutral"

    props = input("props      (vd: hat,sparkles,glasses  | để trống nếu không): ").strip()
    props_list = [p.strip() for p in props.split(",") if p.strip()] if props else []

    rec = {"file_id": fid, "object": obj, "emotion": emo, "props": props_list}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.flush()
    print("✓ saved\n")

out.close()
print("DONE. Labels saved to:", OUT_PATH)
