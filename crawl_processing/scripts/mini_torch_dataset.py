import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMAGES_ROOT = Path(r"data\mini\processed")
META_ROOT   = Path(r"data\mini\metadata")

class MiniEmojiDataset(Dataset):
    def __init__(self, split="train", size=64):
        self.size = size
        # splits
        self.splits = json.loads((META_ROOT/"splits.json").read_text(encoding="utf-8"))
        # prompts (ưu tiên bản labeled)
        p_prompts = META_ROOT/"prompts_labeled.jsonl"
        if not p_prompts.exists():
            p_prompts = META_ROOT/"prompts.jsonl"
        self.records = {}
        with open(p_prompts, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    self.records[obj["file_id"]] = obj
        self.ids = self.splits[split]
        self.tf = T.ToTensor()  # RGBA -> tensor (4,H,W) trong thang 0..1

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        fid = self.ids[idx]
        img_path = IMAGES_ROOT / f"{self.size}px" / f"{fid}.png"
        img = Image.open(img_path).convert("RGBA")
        x = self.tf(img)
        prompt = self.records[fid]["prompt"]
        return x, prompt, fid

if __name__ == "__main__":
    ds = MiniEmojiDataset(split="train", size=64)
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    xb, prompts, fids = next(iter(dl))
    print("batch:", xb.shape, "| examples:", len(ds))
    print("prompt[0]:", prompts[0])
