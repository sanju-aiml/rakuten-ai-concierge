"""
Multilingual training round for the Kaimono AI query parser (Colab or Kaggle, T4 GPU, about 1 hour).

  1. Generates synthetic shopping requests (training/shopping_data.py, same generator as the first round).
  2. Translates plain-English requests into 16 languages with NLLB-200 (pretrained). A translation is kept only
     if every number in the request survived, so prices and budgets stay correct.
  3. Continues QLoRA fine-tuning from OUR model (Sanju1234567/rakuten-query-parser-3b) on English + translated requests,
     so the model reads those languages directly, without a translator in front of it.
  4. Scores exact match per language on held-out translated requests, merges the adapter and uploads
     <you>/rakuten-query-parser-3b-multilingual. The backend uses it automatically when it exists.

Run from the project folder:   %run training/train_multilingual.py
Needs HF_TOKEN (write) in Colab Secrets / Kaggle Secrets / environment.
"""

import json
import os
import random
import re
import subprocess
import sys
import time

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "bitsandbytes", "accelerate", "sentencepiece"])

import torch
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainerCallback, TrainingArguments)

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.getcwd(), "training")
sys.path.insert(0, HERE)

# Free the GPU: stop the website backend if the launcher started it in this runtime (run the launcher again afterwards).
if subprocess.run(["pkill", "-f", "uvicorn app:app"], capture_output=True).returncode == 0:
    print("Stopped the running website backend to free GPU memory. Run the launcher again after training.")
    time.sleep(5)
from shopping_data import SYSTEM_PROMPT, generate_examples, parse_model_output, to_json  # noqa: E402

BASE = os.environ.get("BASE_MODEL", "Sanju1234567/rakuten-query-parser-3b")   # our first-round model
NLLB_ID = "facebook/nllb-200-distilled-600M"
LANGS = {"ja": "jpn_Jpan", "hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml", "kn": "kan_Knda", "ml": "mal_Mlym",
         "bn": "ben_Beng", "mr": "mar_Deva", "zh": "zho_Hans", "ko": "kor_Hang", "es": "spa_Latn", "fr": "fra_Latn",
         "de": "deu_Latn", "pt": "por_Latn", "id": "ind_Latn", "vi": "vie_Latn"}
N_ENGLISH, N_PER_LANG, N_TEST_PER_LANG = 3000, 220, 25
MAX_LEN, MAX_MINUTES = 256, 110
assert torch.cuda.is_available(), "Needs a GPU: Runtime -> Change runtime type -> T4 GPU"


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


HF_TOKEN = secret("HF_TOKEN")
assert HF_TOKEN, "Add HF_TOKEN (write) to Secrets"
api = HfApi(token=HF_TOKEN)
OUT_REPO = f"{api.whoami()['name']}/rakuten-query-parser-3b-multilingual"
t0 = time.time()

# ----------------------------------------------------------------------------- 1. data
ROMANIZED = re.compile(r"\b(naku|kavali|lopu|chupinchu|kosam|mujhe|chahiye|dikhao|sabse|batao|tak|wala|liye|kaavali)\b")
english = generate_examples(N_ENGLISH, seed=101)
pool = [e for e in generate_examples(9000, seed=202) if not ROMANIZED.search(e["request"].lower())]
pool = [e for e in pool if e["request"] not in {x["request"] for x in english}]
random.Random(7).shuffle(pool)
need = N_PER_LANG + N_TEST_PER_LANG
print(f"{len(english)} English-style examples, {len(pool)} plain-English requests available to translate")


def numbers(text):
    return sorted(re.sub(r"(?<=\d)[.,](?=\d{3})", "", n) for n in re.findall(r"\d[\d.,]*\d|\d", text))


print("Loading NLLB-200 for translation...")
ntok = AutoTokenizer.from_pretrained(NLLB_ID)
nmodel = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID, dtype=torch.float16).to("cuda").eval()
ntok.src_lang = "eng_Latn"
translated = {}
for i, (lang, code) in enumerate(LANGS.items()):
    src = pool[i * need * 2:(i + 1) * need * 2]       # twice what we need: some translations get filtered out
    keep = []
    for j in range(0, len(src), 32):
        batch = src[j:j + 32]
        enc = ntok([e["request"] for e in batch], return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
        with torch.no_grad():
            out = nmodel.generate(**enc, forced_bos_token_id=ntok.convert_tokens_to_ids(code), max_new_tokens=96, num_beams=2)
        for e, t in zip(batch, ntok.batch_decode(out, skip_special_tokens=True)):
            if t.strip() and numbers(t) == numbers(e["request"]):
                keep.append({"request": t.strip(), "target": e["target"], "lang": lang})
    translated[lang] = keep[:need]
    print(f"  {lang}: kept {len(keep)} of {len(src)} translations, using {len(translated[lang])}")
del nmodel
torch.cuda.empty_cache()

train = [dict(e, lang="en") for e in english]
test = {}
for lang, rows in translated.items():
    test[lang] = rows[:N_TEST_PER_LANG]
    train += rows[N_TEST_PER_LANG:]
test["en"] = [dict(e, lang="en") for e in generate_examples(N_TEST_PER_LANG, seed=303)]
random.Random(11).shuffle(train)
print("training examples:", len(train), "| test languages:", len(test))
print("sample:", train[0]["lang"], train[0]["request"], "->", to_json(train[0]["target"]))

# ----------------------------------------------------------------------------- 2. model
tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0})
model = prepare_model_for_kbit_training(model)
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


class TimeLimit(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if (time.time() - t0) / 60 > MAX_MINUTES:
            print("Time limit reached, stopping training early.")
            control.should_training_stop = True


args = TrainingArguments(output_dir="/tmp/ml_run", per_device_train_batch_size=8, gradient_accumulation_steps=2,
                         learning_rate=1e-4, num_train_epochs=1, warmup_steps=20, logging_steps=20, save_strategy="no",
                         fp16=True, report_to="none", remove_unused_columns=False, gradient_checkpointing=True)
Trainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[TimeLimit()]).train()

# ----------------------------------------------------------------------------- 3. evaluate per language
model.eval()
tok.padding_side = "left"
scores = {}
for lang, rows in test.items():
    ok = 0
    for j in range(0, len(rows), 16):
        batch = rows[j:j + 16]
        enc = tok([prompt(e["request"]) for e in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
        for e, o in zip(batch, out):
            pred = parse_model_output(tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True))
            ok += pred == e["target"]
    scores[lang] = round(100 * ok / max(1, len(rows)), 1)
    print(f"  exact match {lang}: {scores[lang]}%  ({len(rows)} requests)")
tok.padding_side = "right"

# ----------------------------------------------------------------------------- 4. merge + upload
adapter_dir = "/tmp/ml_adapter"
model.save_pretrained(adapter_dir)
del model
torch.cuda.empty_cache()
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map={"": 0})
merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
api.create_repo(OUT_REPO, exist_ok=True)
merged.push_to_hub(OUT_REPO, token=HF_TOKEN)
tok.push_to_hub(OUT_REPO, token=HF_TOKEN)
table = "\n".join(f"| {k} | {v}% |" for k, v in scores.items())
card = f"""---
license: other
license_name: qwen-research
base_model: {BASE}
language: [en, {', '.join(LANGS)}]
---
# rakuten-query-parser-3b-multilingual

Second training round of the Kaimono AI shopping query parser: continued QLoRA fine-tuning of [{BASE}](https://huggingface.co/{BASE})
on {len(data)} synthetic requests in English, Telugu/Hindi-English mixes and {len(LANGS)} languages
(translated with NLLB-200, keeping only translations whose numbers survived).

Output: one JSON object with keyword_ja, keyword_en, min_price, max_price, sort.

## Exact match on held-out requests (machine-translated, {N_TEST_PER_LANG} per language)

| Language | Exact match |
|---|---|
{table}

Test requests are machine translations of synthetic requests, so real-world accuracy will be lower.
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=OUT_REPO)
json.dump(scores, open("/tmp/multilingual_scores.json", "w"), indent=1)
print(f"\nUploaded https://huggingface.co/{OUT_REPO} in {int((time.time() - t0) / 60)} min. Run colab_launch.py again to use it.")
