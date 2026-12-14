"""
Kaimono AI query parser, 7B: QLoRA fine-tuning of Qwen2.5-7B-Instruct on ~4,000 requests (Colab T4, about 40-45 min;
training itself is capped at 30 min and continues from the Drive checkpoint on the next run if it was not finished).
FULL=1 runs the bigger version (16 languages, 3x the data, about 2 hours).

  1. Synthetic shopping requests: templated + natural descriptions + Telugu/Hindi-English mixes (shopping_data.py),
     plus requests that name a brand or company (backend/brands.py: Sony, Nike, Glico, Uniqlo...).
  2. Translates plain-English requests into 16 languages with NLLB-200 (pretrained); a translation is kept only if
     every number survived, so budgets stay correct.
  3. QLoRA (4-bit base, LoRA r16 on all attention + MLP projections) on everything, one epoch.
  4. Exact match per language and on brand requests, on held-out requests.
  5. Uploads the LoRA adapter as <you>/rakuten-query-parser-7b-lora (small upload, no merge needed: the backend loads
     the 4-bit base + this adapter on any T4). colab_launch.py picks it automatically when a GPU is present.

Run from the project folder:   %run training/train_query_parser_7b.py
Needs HF_TOKEN (write) in Colab Secrets / Kaggle Secrets / environment.
Google Drive (Colab): everything worth keeping goes to My Drive/KaimonoAI: translations, checkpoints every 40 steps
(if Colab disconnects, Run all again and it continues from the last checkpoint), the final adapter and its scores.
The 15 GB base model stays on Colab's own disk, so it does not use your Drive space (needs about 1 GB of Drive).
DRY_RUN=1 runs the whole pipeline on a tiny local model on CPU (for testing the code only).
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

DRY = os.environ.get("DRY_RUN") == "1"
LOCAL_RANK, WORLD = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
MAIN = LOCAL_RANK == 0            # with 2 GPUs (torchrun) only the first process prints, tests and uploads
if not MAIN:
    sys.stdout = open(os.devnull, "w")


def _missing():
    import importlib.util
    need = [pkg for mod, pkg in (("peft", "peft"), ("bitsandbytes", "bitsandbytes"), ("accelerate", "accelerate"),
                                 ("sentencepiece", "sentencepiece")) if importlib.util.find_spec(mod) is None]
    try:
        from importlib.metadata import version
        if tuple(int(x) for x in re.findall(r"\d+", version("transformers"))[:2]) < (4, 56):
            need.append("transformers>=4.56")
    except Exception:
        need.append("transformers>=4.56")
    return need


FULL = os.environ.get("FULL") == "1"
print(f"Kaimono AI 7B training: about {'2 hours' if FULL else '40-45 minutes'}. It prints progress; do not press stop.", flush=True)
if not DRY and WORLD == 1 and _missing():
    pkgs = _missing()
    print(f"Step 0/5: installing {', '.join(pkgs)} (1-3 min, quiet while installing)...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    print("  installed.", flush=True)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less memory fragmentation on a T4
import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig, PrinterCallback,
                          Trainer, TrainerCallback, TrainingArguments)
from transformers.utils import logging as hf_logging
import warnings  # noqa: E402
hf_logging.set_verbosity_error()            # no "max_new_tokens / max_length" spam
warnings.filterwarnings("ignore", category=FutureWarning)
DEV = "cpu" if DRY else f"cuda:{LOCAL_RANK}"

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.getcwd(), "training")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
import shopping_data as SD  # noqa: E402
from brands import BRANDS  # noqa: E402
from shopping_data import SYSTEM_PROMPT, generate_examples, parse_model_output, to_json  # noqa: E402

# Free the GPU: stop the website backend if the launcher started it in this runtime (run the launcher again afterwards).
if MAIN and subprocess.run(["pkill", "-f", "uvicorn app:app"], capture_output=True).returncode == 0:
    print("Stopped the running website backend to free GPU memory. Run the launcher again after training.")
    time.sleep(5)

BASE = os.environ.get("BASE_MODEL", "/tmp/apptest/tiny" if DRY else "Qwen/Qwen2.5-7B-Instruct")
NLLB_ID = "facebook/nllb-200-distilled-600M"
LANGS = {"ja": "jpn_Jpan", "hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml", "kn": "kan_Knda", "ml": "mal_Mlym",
         "zh": "zho_Hans", "ko": "kor_Hang"}
if FULL:
    LANGS.update({"bn": "ben_Beng", "mr": "mar_Deva", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn",
                  "pt": "por_Latn", "id": "ind_Latn", "vi": "vie_Latn"})
# Other languages still work in the app: the backend translates them to English first.
N_ENGLISH, N_BRAND, N_PER_LANG, N_TEST = (60, 30, 6, 3) if DRY else (3000, 700, 170, 25) if FULL else (2400, 600, 125, 12)
MAX_LEN = 4096 if DRY else 192
TRAIN_MINUTES = int(os.environ.get("TRAIN_MINUTES", "120" if FULL else "30"))   # training stops here even if not done
if not DRY:
    assert torch.cuda.is_available(), "Needs a GPU: Kaggle Settings -> Accelerator -> GPU T4 x2 (or Colab T4)"
    free = torch.cuda.mem_get_info(LOCAL_RANK)[0] / 2**30
    if free < 12:
        raise SystemExit(f"Only {free:.1f} GB of GPU memory is free (an earlier run is still holding it). "
                         "Runtime -> Restart session, then Run all again.")


def secret(key):
    if os.environ.get(key, "").strip():       # pasted in the notebook's token cell (no Colab popup)
        return os.environ[key].strip()
    import importlib
    for get in (lambda k: importlib.import_module("google.colab.userdata").get(k),
                lambda k: importlib.import_module("kaggle_secrets").UserSecretsClient().get_secret(k)):
        try:
            v = get(key)
            if v:
                return v.strip()
        except Exception:
            pass
    return os.environ.get(key, "").strip()


HF_TOKEN = "" if DRY else secret("HF_TOKEN")
if not DRY:
    assert HF_TOKEN, "Add HF_TOKEN (write) to Secrets"
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    OUT_REPO = f"{api.whoami()['name']}/rakuten-query-parser-7b-lora"


def mount_drive():
    if os.environ.get("KAIMONO_SAVE_DIR"):
        d = os.environ["KAIMONO_SAVE_DIR"]
    else:
        try:
            from google.colab import drive
            print("Google Drive: tap Connect / Allow in the popup so progress is saved to your Drive...", flush=True)
            drive.mount("/content/drive")
            d = "/content/drive/MyDrive/KaimonoAI"
        except Exception as e:
            if os.path.isdir("/kaggle/working"):
                d = "/kaggle/working/KaimonoAI"          # Kaggle: kept in the notebook's output
            elif WORLD > 1:
                d = "/tmp/KaimonoAI"                     # 2 processes need one shared folder
            else:
                print("Google Drive not used (" + e.__class__.__name__ + "): saving on this machine only.", flush=True)
                return ""
    os.makedirs(d, exist_ok=True)
    try:
        free = shutil.disk_usage(d).free / 2**30
        print(f"  saving to {d} ({free:.1f} GB free)", flush=True)
        if free < 1.2:
            print("  WARNING: less than 1.2 GB free in Drive; checkpoints may fail. Free some space.", flush=True)
    except Exception:
        pass
    return d


SAVE_DIR = mount_drive() if not DRY or os.environ.get("KAIMONO_SAVE_DIR") else ""
if WORLD > 1:
    print(f"Training on {WORLD} GPUs at once: about half the time.", flush=True)
t0 = time.time()
print("Step 1/5: making training data (shopping requests, brands, Telugu/Hindi-English mixes)...", flush=True)

# ----------------------------------------------------------------------------- 1. data
BRAND_TEMPLATES = ["{s} {B} {p} {b}", "{B} {p} {b}, {sc}", "{B} {p} {b}", "{p} by {B} {b}", "i want a {B} {p} {b}", "{s} {B} {p}", "show me {B} {p} {b}",
                   "any good {B} {p}? {b}", "{B} {p}", "{p} from {B}, {b}", "looking for {B} {p}, {sc}",
                   "is there a {B} {p} {b}", "{s} {p} made by {B}", "need {B} {p} asap"]
BRAND_ONLY = ["anything from {B}", "{B} products {b}", "show me {B} stuff", "{B} items {b}", "what does {B} sell",
              "{s} {B} items", "{B} official goods", "i'm a big {B} fan, show me their things"]


def products_for(brand):
    return [p for p in SD.PRODUCTS if p[0] in brand["products"]]     # what this company actually sells


def brand_examples(n, seed):
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        b = rng.choice(BRANDS)
        names = [b["en"], b["en"].lower()] + b["aliases"][:2] + ([b["ja"]] if not b["ja"].isascii() and rng.random() < 0.1 else [])
        shown = rng.choice(names)
        sort, s_adj, s_clause = "standard", "", ""
        if rng.random() < 0.45:
            adjs, clauses, sort = rng.choice(SD.SORTS)
            s_adj, s_clause = rng.choice(adjs), rng.choice(clauses)
        prods = products_for(b)
        if not prods or rng.random() < 0.12:            # brand only: "anything from Uniqlo"
            lo = hi = None
            text = rng.choice([t for t in BRAND_ONLY if ("{s}" in t) == bool(s_adj)])
            budget = ""
            if "{b}" in text and rng.random() < 0.5:
                hi = SD._round_price(rng.choice([3000, 5000, 10000, 20000, 50000]) * rng.uniform(0.6, 1.6))
                budget = rng.choice(SD.BUDGET_MAX).format(x=SD._fmt_price(hi, rng))
            text = text.format(B=shown, b=budget, s=s_adj)
            target = {"keyword_ja": b["ja"], "keyword_en": b["en"], "min_price": lo, "max_price": hi, "sort": sort}
        else:
            en, ja, typical, cat = rng.choice(prods)
            lo = hi = None
            budget = ""
            r = rng.random()
            if r < 0.4:
                hi = SD._round_price(typical * rng.uniform(0.6, 2.5))
                budget = rng.choice(SD.BUDGET_MAX).format(x=SD._fmt_price(hi, rng))
            elif r < 0.5:
                lo, hi = SD._round_price(typical * rng.uniform(0.4, 0.9)), SD._round_price(typical * rng.uniform(1.2, 2.5))
                budget = rng.choice(SD.BUDGET_RANGE).format(x=SD._fmt_price(lo, rng), y=SD._fmt_price(hi, rng))
            ok = [t for t in BRAND_TEMPLATES if ("{b}" in t) == bool(budget) and (("{s}" in t or "{sc}" in t) == bool(s_adj))]
            text = rng.choice(ok).format(B=shown, p=en, b=budget, s=s_adj, sc=s_clause)
            target = {"keyword_ja": f"{b['ja']} {ja}", "keyword_en": f"{b['en']} {en}", "min_price": lo, "max_price": hi,
                      "sort": sort}
        text = re.sub(r"\s+", " ", text).strip(" ,")
        if text not in seen:
            seen.add(text)
            out.append({"request": text, "target": target, "brand": True})
    return out


ROMANIZED = re.compile(r"\b(naku|kavali|lopu|chupinchu|kosam|mujhe|chahiye|dikhao|sabse|batao|tak|wala|liye|kaavali|ga)\b")
english = [dict(e, lang="en") for e in generate_examples(N_ENGLISH, seed=101)] + \
          [dict(e, lang="en") for e in brand_examples(N_BRAND, seed=102)]
seen = {e["request"] for e in english}
pool = [e for e in generate_examples(N_PER_LANG * 40, seed=202) + brand_examples(N_PER_LANG * 8, seed=203)
        if not ROMANIZED.search(e["request"].lower()) and e["request"] not in seen]
random.Random(7).shuffle(pool)
need = N_PER_LANG + N_TEST
print(f"{len(english)} English/mixed examples ({N_BRAND} with brands), {len(pool)} plain-English requests to translate")


def numbers(text):
    return sorted(re.sub(r"(?<=\d)[.,](?=\d{3})", "", n) for n in re.findall(r"\d[\d.,]*\d|\d", text))


translated = {}
CACHE = os.path.join(SAVE_DIR, f"translations_{len(LANGS)}x{need}.json") if SAVE_DIR else ""
if CACHE and os.path.exists(CACHE):
    translated = json.load(open(CACHE))
    print(f"Step 2/5: using saved translations from Drive ({sum(map(len, translated.values()))} requests)", flush=True)
elif CACHE and not MAIN:                         # the other GPU waits for the first one's translations
    while not os.path.exists(CACHE):
        time.sleep(3)
    time.sleep(2)
    translated = json.load(open(CACHE))
elif DRY:
    for i, lang in enumerate(LANGS):
        translated[lang] = [dict(e, lang=lang) for e in pool[i * need:(i + 1) * need]]
else:
    print(f"Step 2/5: translating requests into {len(LANGS)} languages with NLLB-200 (2-8 min)...", flush=True)
    ntok = AutoTokenizer.from_pretrained(NLLB_ID)
    nmodel = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID, dtype=torch.float16).to(DEV).eval()
    ntok.src_lang = "eng_Latn"
    for i, (lang, code) in enumerate(LANGS.items()):
        src = pool[i * need * 2:(i + 1) * need * 2]      # twice what we need: some translations get filtered out
        keep = []
        for j in range(0, len(src), 32):
            batch = src[j:j + 32]
            enc = ntok([e["request"] for e in batch], return_tensors="pt", padding=True, truncation=True, max_length=96).to(DEV)
            with torch.no_grad():
                out = nmodel.generate(**enc, forced_bos_token_id=ntok.convert_tokens_to_ids(code), max_new_tokens=96, num_beams=1)
            for e, t in zip(batch, ntok.batch_decode(out, skip_special_tokens=True)):
                if t.strip() and numbers(t) == numbers(e["request"]):
                    keep.append({**e, "request": t.strip(), "lang": lang})
        translated[lang] = keep[:need]
        print(f"  {lang}: kept {len(keep)} of {len(src)} translations, using {len(translated[lang])}")
    del nmodel
    torch.cuda.empty_cache()
if CACHE and MAIN and not os.path.exists(CACHE):
    json.dump(translated, open(CACHE + ".tmp", "w"), ensure_ascii=False)
    os.replace(CACHE + ".tmp", CACHE)              # appears all at once for the other GPU

train = list(english)
test = {}
for lang, rows in translated.items():
    test[lang] = rows[:N_TEST]
    train += rows[N_TEST:]
test["en"] = [dict(e, lang="en") for e in generate_examples(N_TEST, seed=303)]
test["brands"] = [dict(e, lang="en") for e in brand_examples(N_TEST * 2, seed=304)]
random.Random(11).shuffle(train)
print("training examples:", len(train), "| test sets:", len(test))
print("sample:", train[0]["lang"], train[0]["request"], "->", to_json(train[0]["target"]))

# ----------------------------------------------------------------------------- 2. model
print(f"Step 3/5: loading {BASE} in 4-bit (first time downloads about 15 GB, 3-8 min)...", flush=True)
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
if DRY:
    model = AutoModelForCausalLM.from_pretrained(BASE)
else:
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": LOCAL_RANK}, dtype=torch.float16)
# Not prepare_model_for_kbit_training(): it turns the 152k-word input and output layers into float32 (+4 GB),
# which runs a 15 GB T4 out of memory. Gradient checkpointing + input grads is all QLoRA needs here.
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
model.is_parallelizable = True     # Kaggle has 2 GPUs: keep the 4-bit model on GPU 0, no DataParallel
model.model_parallel = True


def prompt(request):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": request}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode(e):
    p = tok(prompt(e["request"]), add_special_tokens=False)["input_ids"]
    a = tok(to_json(e["target"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


data = [x for x in (encode(e) for e in train) if len(x["input_ids"]) <= MAX_LEN]
print(f"encoded {len(data)} examples (dropped {len(train) - len(data)} longer than {MAX_LEN} tokens)")


def collate(batch):
    w = max(len(b["input_ids"]) for b in batch)
    return {"input_ids": torch.tensor([b["input_ids"] + [tok.pad_token_id] * (w - len(b["input_ids"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (w - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (w - len(b["labels"])) for b in batch])}


class Progress(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        over = (time.time() - train_start) / 60 > TRAIN_MINUTES
        if WORLD > 1:                              # all GPUs must stop at the same step
            import torch.distributed as dist
            flag = torch.tensor([1 if over else 0], device=DEV)
            dist.broadcast(flag, 0)
            over = bool(flag.item())
        if over:
            print(f"  {TRAIN_MINUTES} min training budget reached: stopping here (the adapter is still tested and uploaded).",
                  flush=True)
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            done = state.global_step / max(1, state.max_steps)
            spent = (time.time() - train_start) / 60
            left = min(spent / max(done, 1e-6) * (1 - done), TRAIN_MINUTES - spent) if done else 0
            print(f"  step {state.global_step}/{state.max_steps}  loss {logs['loss']:.4f}  ~{max(left, 0):.0f} min of training left",
                  flush=True)


import inspect  # noqa: E402
_ta = inspect.signature(TrainingArguments.__init__).parameters
_group = ({"train_sampling_strategy": "group_by_length"} if "train_sampling_strategy" in _ta     # transformers 5
          else {"group_by_length": True} if "group_by_length" in _ta else {})                   # transformers 4
if "auto_find_batch_size" in _ta and not DRY and WORLD == 1:
    _group["auto_find_batch_size"] = True     # starts at 8 per step (faster); halves it by itself if the GPU runs out of memory
CKPT_DIR = os.path.join(SAVE_DIR, "checkpoints") if SAVE_DIR else "/tmp/q7_run"
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "40"))
args = TrainingArguments(output_dir=CKPT_DIR, per_device_train_batch_size=1 if DRY else 8,
                         gradient_accumulation_steps=1 if DRY else max(1, 2 // WORLD),  # 16 per step on 1 or 2 GPUs
                         learning_rate=2e-4, num_train_epochs=1,
                         warmup_steps=2 if DRY else 10, lr_scheduler_type="cosine", logging_steps=5 if DRY else 10,
                         save_strategy="steps" if SAVE_DIR else "no", save_steps=SAVE_STEPS, save_total_limit=1,
                         fp16=not DRY, report_to="none", remove_unused_columns=False,
                         gradient_checkpointing=not DRY, gradient_checkpointing_kwargs={"use_reentrant": False},
                         disable_tqdm=True, use_cpu=DRY, ddp_find_unused_parameters=False if WORLD > 1 else None,
                         **_group)   # batches of similar length: much less padding
print(f"Step 4/5: training on {len(data)} examples (at most {TRAIN_MINUTES} min; loss and time left are printed as it goes)...",
      flush=True)
train_start = time.time()
trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[Progress()])
trainer.remove_callback(PrinterCallback)          # our Progress callback prints loss + time left instead
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
last = get_last_checkpoint(CKPT_DIR) if SAVE_DIR and os.path.isdir(CKPT_DIR) else None
if last:
    print(f"  continuing from the checkpoint saved in Drive: {os.path.basename(last)}", flush=True)
result = trainer.train(resume_from_checkpoint=last)
finished = trainer.state.global_step >= trainer.state.max_steps
if not MAIN:
    sys.exit(0)                                    # the first GPU tests, saves and uploads
train_min = round((time.time() - train_start) / 60, 1)
print(f"training done in {train_min} min, final loss {result.training_loss:.4f}")

# ----------------------------------------------------------------------------- 3. evaluate
print("Step 5/5: testing on held-out requests and uploading...", flush=True)
model.eval()
tok.padding_side = "left"
scores, dev = {}, model.device
for name, rows in test.items():
    ok = 0
    for j in range(0, len(rows), 16):
        batch = rows[j:j + 16]
        enc = tok([prompt(e["request"]) for e in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
        for e, o in zip(batch, out):
            pred = parse_model_output(tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True))
            ok += pred == e["target"]
    scores[name] = round(100 * ok / max(1, len(rows)), 1)
    print(f"  exact match {name}: {scores[name]}%  ({len(rows)} requests)")
tok.padding_side = "right"

# ----------------------------------------------------------------------------- 4. upload the adapter
adapter_dir = "/tmp/q7_adapter"
model.save_pretrained(adapter_dir)
tok.save_pretrained(adapter_dir)
table = "\n".join(f"| {k} | {v}% |" for k, v in scores.items())
card = f"""---
license: apache-2.0
base_model: {BASE}
library_name: peft
language: [en, {', '.join(LANGS)}]
---
# rakuten-query-parser-7b-lora

Kaimono AI shopping query parser, 7B. QLoRA adapter (r=16, all attention and MLP projections) for
[{BASE}](https://huggingface.co/{BASE}), trained on {len(data)} synthetic requests: English, Telugu/Hindi-English
mixes, requests naming {len(BRANDS)} brands and companies, and {len(LANGS)} languages translated with NLLB-200
(only translations whose numbers survived). One epoch, {train_min} min, final training loss {result.training_loss:.4f}.

Output: one JSON object with keyword_ja, keyword_en, min_price, max_price, sort, for Rakuten Ichiba search.
Load the base in 4-bit (nf4) and apply this adapter with PEFT.

## Exact match on held-out requests

| Test set | Exact match |
|---|---|
{table}

Non-English test requests are machine translations of synthetic requests, so real-world accuracy will be lower.
"""
open(os.path.join(adapter_dir, "README.md"), "w").write(card)
json.dump(scores, open("/tmp/q7_scores.json", "w"), indent=1)
if SAVE_DIR:
    final_dir = os.path.join(SAVE_DIR, "rakuten-query-parser-7b-lora")
    shutil.copytree(adapter_dir, final_dir, dirs_exist_ok=True)
    json.dump(scores, open(os.path.join(SAVE_DIR, "scores.json"), "w"), indent=1)
    print("Saved the adapter and scores to Drive:", final_dir, flush=True)
    if finished:
        shutil.rmtree(CKPT_DIR, ignore_errors=True)       # done: free the Drive space used by checkpoints
    else:
        print("Training stopped at the time limit: Run all again later to continue from the Drive checkpoint.", flush=True)
if DRY:
    print("DRY RUN: adapter saved to", adapter_dir, "(not uploaded)")
else:
    api.create_repo(OUT_REPO, exist_ok=True)
    api.upload_folder(repo_id=OUT_REPO, folder_path=adapter_dir, commit_message="Kaimono AI 7B query parser adapter")
    print(f"\nUploaded https://huggingface.co/{OUT_REPO} in {int((time.time() - t0) / 60)} min.")
    print("Run the launcher again (Run all): it uses the 7B model automatically on a GPU.")
