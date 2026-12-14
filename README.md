# Kaimono AI: shop Rakuten Ichiba in your own language

An AI shopping concierge for Rakuten Ichiba. You **type it, say it in any of 25 languages, or point your camera** at a barcode, a QR code or the item itself. A **3B language model I fine-tuned** turns the request into the exact Japanese search on Rakuten Ichiba (product keyword in Japanese, budget, sort order), and the answer is read back to you in your language.

- **Website:** https://kaimono-ai.vercel.app
- **Model:** [Sanju1234567/rakuten-query-parser-3b](https://huggingface.co/Sanju1234567/rakuten-query-parser-3b)

> "naku 3000 lopu matcha kavali" → `{"keyword_ja": "抹茶", "keyword_en": "matcha", "min_price": null, "max_price": 3000, "sort": "standard"}` → Rakuten Ichiba search for 抹茶 up to ¥3,000

Unofficial demo. Not affiliated with, endorsed by or sponsored by Rakuten Group, Inc.

## Results

Same 200 held-out requests for both parsers. Exact match = every field right.

| Parser | Exact match |
|---|---|
| Rule-based parser | 67.0% |
| **Fine-tuned 3B model** | **95.5%** |

| Field | Accuracy |
|---|---|
| keyword_ja | 98.0% |
| keyword_en | 98.5% |
| min_price | 97.5% |
| max_price | 97.0% |
| sort | 100% |

The test requests come from the same synthetic generator as the training data, so real-world accuracy will be lower. Every live search can be rated Yes/No on the website; ratings are stored and backed up as data for the next training round.

## Features

| Input | How it works | Model |
|---|---|---|
| Typed text, English or Telugu/Hindi-English | read directly by the fine-tuned model | **ours**: rakuten-query-parser-7b-lora (GPU) / -3b (CPU) |
| Typed text in 24 other languages | translated to English, then the fine-tuned model (the 7B also trained on 16 languages) | NLLB-200 1.3B (pretrained) + ours |
| Voice in any of those languages | pick the language you speak (or auto-detect among the 25), auto-stop on silence, volume normalised, transcribed, translated | Whisper large-v3-turbo (pretrained) + NLLB + ours |
| Brands and companies | 140+ brands found in requests, barcodes and logos in photos; searches that brand and suggests its other products | brand list + CLIP |
| Barcode (JAN/EAN/UPC) | read live in the browser (BarcodeDetector or ZXing), looked up in Open Food Facts / UPCitemdb, Rakuten searched by the code | none |
| QR code | links open, text is searched | none |
| Photo of an item | zero-shot recognition over 260+ product names and brand logos (fine-tunable with your photos) | CLIP ViT-L/14 (GPU) or B/16 (pretrained or fine-tuned) |
| Never a dead end | closest product when nothing matches exactly, related items, more from the same brand, a link without filters | ours + CLIP text similarity |
| Voice-over | answer translated to the chosen language and spoken with the phone's own voices | NLLB-200 + browser speech synthesis |

Pretrained models are labelled as such; the shopping query parser is the model I trained.

## How it works

1. **Website** (`frontend/`): one HTML page with a Three.js 3D background. It reads `config.json` to find the backend, shows whether the live model is online, and sends the request.
2. **Backend** (`backend/app.py`): FastAPI service that runs the fine-tuned model on a GPU and returns the search JSON plus a Rakuten Ichiba search link. If the model output is not valid JSON, a rule-based parser answers instead.
3. **Database**: SQLite stores every search and every rating (`/api/stats` shows totals). The Colab launcher backs it up to a private Hugging Face dataset every 10 minutes.
4. **Offline mode**: when the GPU backend is off, the website still works with an in-browser copy of the rule-based parser and says so on screen.

| Endpoint | What it does |
|---|---|
| `GET /api/health` | model, device and which extra features are ready |
| `POST /api/parse` `{"text": "...", "speak": "auto"}` | any language → search params, Rakuten link, voice-over text |
| `POST /api/transcribe` (form: `audio`) | speech in any language → transcript, English, search |
| `POST /api/image` (form: `image`, `hint`) | photo → top-3 item guesses with Japanese names → search |
| `POST /api/barcode` `{"code": "...", "format": "ean_13"}` | product name lookup + Rakuten search, or QR link/text |
| `POST /api/feedback` `{"search_id": 1, "correct": true}` | stores a rating |
| `GET /api/stats` | searches, model answers, ratings, share rated correct |

## Model and training

**7B** (`training/train_query_parser_7b.py`, about 2 h on a Kaggle/Colab T4, or `Kaimono_7B_training.ipynb` with Kaggle "Save & Run All"):
`Qwen/Qwen2.5-7B-Instruct` with QLoRA (4-bit base, LoRA r16 on all attention and MLP projections) on English, Telugu/Hindi-English,
brand requests and 16 NLLB-translated languages; reports exact match per language and on brand requests; uploads the LoRA
adapter `rakuten-query-parser-7b-lora`. The backend loads the 4-bit base + adapter on any T4 and falls back to 3B on CPU.

**3B, round 1:**

- Base: `Qwen/Qwen2.5-3B-Instruct`, fine-tuned with QLoRA (4-bit base, ~30M trainable parameters).
- Data: 3,400 synthetic shopping requests (templated, natural and Telugu/Hindi-English mixed) from a 142-product English→Japanese vocabulary with synonyms, modifiers, budgets and sort intents. 200 more held out for testing.
- One epoch on a free Google Colab T4 GPU in about 18 minutes; training loss went from 0.63 to below 0.005.
- Script: `training/train_query_parser_3b.py` (one Colab cell; reads `HF_TOKEN` from Colab Secrets to upload the model).

**Round 2, multilingual** (`training/train_multilingual.py`, ~1 h on a T4): translates plain-English requests into 16 languages with NLLB-200, keeps only translations in which every number survived, continues QLoRA training from the round-1 model, reports exact match per language, and uploads `rakuten-query-parser-3b-multilingual`. The launcher uses it automatically once it exists.

**Images** (`training/train_image_clip.py`): fine-tunes CLIP on your own photos (one folder per product in Google Drive) or any Hugging Face image-classification dataset, compares accuracy before and after, and uploads `kaimono-clip-products` only if it improved.

## Run it yourself (free Colab GPU)

1. Colab → Runtime → Change runtime type → **T4 GPU**.
2. Colab Secrets (key icon): `HF_TOKEN` (Hugging Face write token), optional `VERCEL_TOKEN` (vercel.com → Settings → Tokens) and `GITHUB_TOKEN`. Turn on Notebook access.
3. Run:

```
!git clone https://github.com/sanju-aiml/rakuten-ai-concierge
%cd rakuten-ai-concierge
%run colab_launch.py
```

The launcher starts the backend, opens a free tunnel (Gradio share, Cloudflare or localhost.run), publishes the website to a static Hugging Face Space and to Vercel with the current backend address, and pushes the code to GitHub. Keep the Colab tab open while you use the live model. It also runs on Kaggle (GPU T4, Internet on, same secrets).

Hugging Face now requires a PRO plan to host Gradio/Docker Spaces, so the website is a free static Space and the model runs on Colab.

## Repository

```
backend/    FastAPI app (app.py), voice/translation/vision/barcodes (extras.py), SQLite, rule parser + vocabulary
frontend/   index.template.html (source) and index.html (built, with the vocabulary inlined)
training/   round 1 QLoRA script, multilingual round, CLIP image fine-tuning, data generator
build_frontend.py   builds frontend/index.html from the template and backend vocabulary
colab_launch.py     one-command launch on Colab
```

## Author

**P. Sanjay Kumar**, final-year B.Tech CSE (AI & ML), GMR Institute of Technology, India, graduating April 2027.
[GitHub](https://github.com/sanju-aiml) · [LinkedIn](https://linkedin.com/in/sanjay-kumar-357011369) · [Hugging Face](https://huggingface.co/Sanju1234567) · 7082.sanjaykumar@gmail.com

Code: MIT license. Model weights: 7B adapter on Qwen2.5-7B-Instruct (Apache-2.0); 3B derived from Qwen2.5-3B-Instruct (Qwen Research License). Pretrained models used as-is: Whisper (MIT), CLIP (MIT), NLLB-200 (CC-BY-NC-4.0, non-commercial). Brand names and site icons belong to their owners and are shown only to label which brand was found. Product data: Open Food Facts (ODbL), UPCitemdb.
