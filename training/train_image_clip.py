"""
Fine-tune CLIP to recognise products in your own photos (Colab or Kaggle, T4 GPU, 10-30 min).

Data: one folder per product, named with a product name from the app's vocabulary, for example
    MyDrive/kaimono_photos/rice cooker/1.jpg, 2.jpg, ...
    MyDrive/kaimono_photos/matcha/...
About 15-30 photos per product taken with a phone is enough to start. Or set HF_DATASET to a Hugging Face
image-classification dataset (columns IMAGE_COL and LABEL_COL).

What it does:
  1. measures zero-shot accuracy of the pretrained CLIP (openai/clip-vit-base-patch16) on 20% of your photos,
  2. fine-tunes the last vision layers + projections against the product-name prompts the app uses,
  3. measures accuracy again, and uploads <you>/kaimono-clip-products if it got better.
The backend uses that model automatically (CLIP_ID) the next time colab_launch.py runs.

Run from the project folder:   %run training/train_image_clip.py
"""

import importlib
import os
import time
import random
import subprocess
import sys

import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.getcwd(), "training")

# Free the GPU: stop the website backend if the launcher started it in this runtime (run the launcher again afterwards).
if subprocess.run(["pkill", "-f", "uvicorn app:app"], capture_output=True).returncode == 0:
    print("Stopped the running website backend to free GPU memory. Run the launcher again after training.")
    time.sleep(5)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
from extras import vision_labels  # noqa: E402  (the label list the app chooses from)

DATA_DIR = os.environ.get("DATA_DIR", "/content/drive/MyDrive/kaimono_photos")
HF_DATASET, IMAGE_COL, LABEL_COL = os.environ.get("HF_DATASET", ""), os.environ.get("IMAGE_COL", "image"), os.environ.get("LABEL_COL", "label")
BASE = "openai/clip-vit-base-patch16"
EPOCHS, LR, BATCH = 6, 2e-5, 32
dev = "cuda" if torch.cuda.is_available() else "cpu"


def secret(key):
    if os.environ.get(key, "").strip():       # pasted in the notebook's token cell (no Colab popup)
        return os.environ[key].strip()
    for get in (lambda k: importlib.import_module("google.colab.userdata").get(k),
                lambda k: importlib.import_module("kaggle_secrets").UserSecretsClient().get_secret(k)):
        try:
            v = get(key)
            if v:
                return v.strip()
        except Exception:
            pass
    return os.environ.get(key, "").strip()


# ----------------------------------------------------------------------------- data
samples = []   # (PIL image loader, label)
if HF_DATASET:
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split="train")
    names = ds.features[LABEL_COL].names if hasattr(ds.features[LABEL_COL], "names") else None
    for row in ds:
        lab = names[row[LABEL_COL]] if names else str(row[LABEL_COL])
        samples.append((row[IMAGE_COL], lab.replace("_", " ").lower()))
else:
    if DATA_DIR.startswith("/content/drive") and not os.path.isdir("/content/drive/MyDrive"):
        try:
            importlib.import_module("google.colab.drive").mount("/content/drive")
        except Exception as e:
            print("Could not mount Google Drive:", e)
    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"No photos found at {DATA_DIR}. Make one folder per product (for example 'rice cooker') with "
                         "15-30 photos each, or set HF_DATASET.")
    for lab in sorted(os.listdir(DATA_DIR)):
        folder = os.path.join(DATA_DIR, lab)
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    samples.append((os.path.join(folder, f), lab.strip().lower()))

known = {en: ja for en, ja, _ in vision_labels()}
classes = sorted({lab for _, lab in samples})
unknown = [c for c in classes if c not in known]
if unknown:
    print("Not in the app's vocabulary (they train, but the app shows no Japanese name for them):", unknown)
if len(classes) < 2:
    raise SystemExit("Need photos of at least 2 products.")
print(f"{len(samples)} photos, {len(classes)} products")


def load(x):
    img = x if isinstance(x, Image.Image) else Image.open(x)
    return ImageOps.exif_transpose(img).convert("RGB")


random.Random(0).shuffle(samples)
by_class = {}
for s in samples:
    by_class.setdefault(s[1], []).append(s)
train, test = [], []
for lab, rows in by_class.items():
    k = max(1, len(rows) // 5)
    test += rows[:k]
    train += rows[k:]
cid = {c: i for i, c in enumerate(classes)}

# ----------------------------------------------------------------------------- model
proc = CLIPProcessor.from_pretrained(BASE)
model = CLIPModel.from_pretrained(BASE).to(dev)


def feats(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def text_matrix():
    t = proc(text=[f"a photo of {c}, a product" for c in classes], return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        f = feats(model.get_text_features(**t))
    return f / f.norm(dim=-1, keepdim=True)


def accuracy(rows):
    model.eval()
    tm, ok = text_matrix(), 0
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        px = proc(images=[load(x) for x, _ in batch], return_tensors="pt").to(dev)
        with torch.no_grad():
            f = feats(model.get_image_features(**px))
        pred = ((f / f.norm(dim=-1, keepdim=True)) @ tm.T).argmax(-1).tolist()
        ok += sum(p == cid[lab] for p, (_, lab) in zip(pred, batch))
    return ok / max(1, len(rows))


before = accuracy(test)
print(f"zero-shot accuracy before training: {before:.1%} on {len(test)} test photos")

for p in model.parameters():
    p.requires_grad = False
trainable = [model.visual_projection, model.vision_model.post_layernorm, *model.vision_model.encoder.layers[-2:]]
for m in trainable:
    for p in m.parameters():
        p.requires_grad = True
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.05)
tm = text_matrix().detach()                   # text side stays fixed: the app's prompts
for epoch in range(EPOCHS):
    model.train()
    random.shuffle(train)
    total = 0.0
    for i in range(0, len(train), BATCH):
        batch = train[i:i + BATCH]
        px = proc(images=[load(x) for x, _ in batch], return_tensors="pt").to(dev)
        f = feats(model.get_image_features(**px))
        logits = 100.0 * (f / f.norm(dim=-1, keepdim=True)) @ tm.T
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([cid[lab] for _, lab in batch], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(batch)
    print(f"epoch {epoch + 1}/{EPOCHS}: loss {total / len(train):.3f}, test accuracy {accuracy(test):.1%}")

after = accuracy(test)
print(f"accuracy: {before:.1%} before -> {after:.1%} after")
if after <= before:
    raise SystemExit("No improvement, nothing uploaded. Add more varied photos and try again.")
HF_TOKEN = secret("HF_TOKEN")
if HF_TOKEN:
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    repo = f"{api.whoami()['name']}/kaimono-clip-products"
    api.create_repo(repo, exist_ok=True)
    model.push_to_hub(repo, token=HF_TOKEN)
    proc.push_to_hub(repo, token=HF_TOKEN)
    print(f"Uploaded https://huggingface.co/{repo}. Run colab_launch.py again to use it.")
else:
    model.save_pretrained("/tmp/kaimono-clip-products")
    proc.save_pretrained("/tmp/kaimono-clip-products")
    print("No HF_TOKEN: saved to /tmp/kaimono-clip-products")
