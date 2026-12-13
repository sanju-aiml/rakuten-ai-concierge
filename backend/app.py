"""
Kaimono AI backend: FastAPI + our fine-tuned 3B model + SQLite.

Endpoints
  GET  /api/health      model status + which extra features are ready
  POST /api/parse       {"text": "...", "speak": "auto"} any language -> Rakuten search params from our model
  POST /api/transcribe  form: audio=<recording>  speech in any language -> text -> search
  POST /api/image       form: image=<photo>, hint="under 3000 yen"  item recognition -> search
  POST /api/barcode     {"code": "4901234567890", "format": "ean_13"}  JAN/EAN/UPC or QR -> product + search
  POST /api/feedback    {"search_id": 1, "correct": true, "note": ""}
  GET  /api/stats       searches served, feedback, share marked correct
  GET  /                the website (frontend/index.html)

Env: MODEL_ID (Hugging Face model id or local path), DB_PATH, FRONTEND_DIR
Run: uvicorn app:app --host 0.0.0.0 --port 8000
"""

import json
import os
import re
import sqlite3
import threading
import time
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import extras
from shopping_parser import SYSTEM_PROMPT, _find_budget, _find_sort, parse_model_output, rule_parse

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = os.environ.get("MODEL_ID", "").strip()
DB_PATH = os.environ.get("DB_PATH", os.path.join(HERE, "kaimono.db"))
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", os.path.join(HERE, "..", "frontend"))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
_model, _tokenizer, DEVICE = None, None, "none"
MODEL_STATUS = "rule-based parser (no MODEL_ID set)"
_gen_lock = threading.Lock()

if MODEL_ID:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        if torch.cuda.is_available():
            _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda")
            DEVICE = "GPU"
        else:
            _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
            DEVICE = "CPU"
        _model.eval()
        MODEL_STATUS = f"fine-tuned model {MODEL_ID}"
    except Exception as exc:  # keep serving with the rule parser
        _model, _tokenizer = None, None
        MODEL_STATUS = f"model failed to load ({exc.__class__.__name__}); rule-based parser"


extras.start_background_loading()


def model_parse(text):
    import torch

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]
    prompt = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    with _gen_lock, torch.no_grad():
        out = _model.generate(**inputs, max_new_tokens=120, do_sample=False,
                              pad_token_id=_tokenizer.eos_token_id)
    raw = _tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return parse_model_output(raw)


def understand(text):
    if _model is not None:
        params = model_parse(text)
        if params:
            return params, "model"
        return rule_parse(text), "rules-fallback"
    return rule_parse(text), "rules"


def rakuten_url(params):
    """Rakuten Ichiba's own search page for these params."""
    words = params["keyword_ja"].split()
    url = "https://search.rakuten.co.jp/search/mall/" + "+".join(quote(w, safe="") for w in words) + "/"
    q = []
    if params.get("min_price"):
        q.append(f"min={int(params['min_price'])}")
    if params.get("max_price"):
        q.append(f"max={int(params['max_price'])}")
    s = {"+itemPrice": "2", "-itemPrice": "3"}.get(params.get("sort"))
    if s:
        q.append(f"s={s}")
    return url + ("?" + "&".join(q) if q else "")


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db_lock = threading.Lock()
with _db_lock:
    _db.executescript("""
    CREATE TABLE IF NOT EXISTS searches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL, text TEXT NOT NULL, params TEXT, parser TEXT, ms INTEGER);
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL, search_id INTEGER NOT NULL REFERENCES searches(id),
        correct INTEGER NOT NULL, note TEXT);
    """)
    _db.commit()


def db_exec(sql, args=()):
    with _db_lock:
        cur = _db.execute(sql, args)
        _db.commit()
        return cur


def db_one(sql, args=()):
    with _db_lock:
        return _db.execute(sql, args).fetchone()


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="Kaimono AI backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


class ParseIn(BaseModel):
    text: str
    speak: str = "auto"      # voice-over language: "auto" = the language the user wrote/spoke in


class BarcodeIn(BaseModel):
    code: str
    format: str = ""
    speak: str = "auto"


class FeedbackIn(BaseModel):
    search_id: int
    correct: bool
    note: str = ""


@app.get("/api/health")
def health():
    return {"ok": True, "model": MODEL_STATUS, "device": DEVICE, "live_model": _model is not None, **extras.status()}


ORDER_WORDS = {"+itemPrice": "cheapest first", "-itemPrice": "most expensive first", "-reviewAverage": "best rated first",
               "-reviewCount": "most reviewed first", "-updateTimestamp": "newest first"}


def speech_for(params, lang, prefix=""):
    """Voice-over sentence in English, translated to the user's language when possible."""
    if params:
        s = f"Searching Rakuten for {params['keyword_en'] or params['keyword_ja']}"
        if params.get("min_price") and params.get("max_price"):
            s += f", between {params['min_price']} and {params['max_price']} yen"
        elif params.get("max_price"):
            s += f", up to {params['max_price']} yen"
        elif params.get("min_price"):
            s += f", from {params['min_price']} yen"
        if params.get("sort") in ORDER_WORDS:
            s += f", {ORDER_WORDS[params['sort']]}"
        s += "."
    else:
        s = "Sorry, I could not tell which product you want."
    s = prefix + s
    out = extras.translate(s, "en", lang) if lang not in ("en", None) else None
    return {"text": out or s, "lang": extras.voice_tag(lang if out else "en")}


def run_search(text, source, lang_hint=None, speak="auto", text_en=None, extra=None):
    """Shared by typed, spoken and scanned input: language -> English -> our model -> saved search."""
    start = time.time()
    if text_en is None:
        text_en, lang, translated = extras.to_english(text, lang_hint)
    else:
        lang, translated = lang_hint or "en", text_en != text
    params, parser = understand(text_en)
    ms = int((time.time() - start) * 1000)
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[{source}:{lang}] {text}", json.dumps(params, ensure_ascii=False) if params else None, parser, ms))
    voice_lang = lang if speak == "auto" else speak
    return {"id": cur.lastrowid, "params": params, "parser": parser, "ms": ms, "device": DEVICE,
            "rakuten_url": rakuten_url(params) if params else None, "lang": lang, "text": text,
            "text_en": text_en if translated else None, "speech": speech_for(params, voice_lang), **(extra or {})}


@app.post("/api/parse")
def parse(body: ParseIn):
    text = body.text.strip()[:300]
    if not text:
        raise HTTPException(400, "empty request")
    if extras.is_product_code(text):
        return barcode(BarcodeIn(code=text, format="typed", speak=body.speak))
    return run_search(text, "text", speak=body.speak)


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), speak: str = Form("auto")):
    if not extras.READY["voice"]:
        raise HTTPException(503, "voice model is still loading" if "voice" not in extras.ERRORS else extras.ERRORS["voice"])
    data = await audio.read()
    if len(data) > 8_000_000:
        raise HTTPException(413, "recording too long")
    try:
        heard = extras.transcribe(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not heard["text"]:
        raise HTTPException(400, "I could not hear any words")
    return run_search(heard["text"], "voice", lang_hint=heard["lang"], speak=speak, text_en=heard["text_en"])


@app.post("/api/image")
async def image(image: UploadFile = File(...), hint: str = Form(""), speak: str = Form("auto")):
    if not extras.READY["vision"]:
        raise HTTPException(503, "vision model is still loading" if "vision" not in extras.ERRORS else extras.ERRORS["vision"])
    data = await image.read()
    if len(data) > 12_000_000:
        raise HTTPException(413, "image too large")
    try:
        labels = extras.classify_image(data)
    except Exception as e:
        raise HTTPException(400, f"could not read the image ({e.__class__.__name__})")
    best = labels[0]
    hint_en = extras.to_english(hint)[0] if hint.strip() else ""
    lo, hi = _find_budget(hint_en) if hint_en else (None, None)
    params = {"keyword_ja": best["ja"], "keyword_en": best["en"], "min_price": lo, "max_price": hi,
              "sort": _find_sort(hint_en) if hint_en else "standard"}
    lang = extras.detect_lang(hint) if hint.strip() else "en"
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[image] {best['en']} {best['score']} {hint}", json.dumps(params, ensure_ascii=False), "vision", 0))
    sure = "" if best["score"] >= 0.35 else "I am not fully sure. "
    return {"id": cur.lastrowid, "params": params, "parser": "vision", "ms": 0, "device": DEVICE, "labels": labels,
            "rakuten_url": rakuten_url(params), "lang": lang, "text": hint, "text_en": None,
            "speech": speech_for(params, lang if speak == "auto" else speak, prefix=f"This looks like {best['en']}. {sure}")}


@app.post("/api/barcode")
def barcode(body: BarcodeIn):
    code = body.code.strip()[:500]
    if not code:
        raise HTTPException(400, "empty code")
    if re.match(r"https?://", code):
        return {"type": "url", "url": code, "speech": speech_for(None, "en") | {"text": "This QR code is a link."}}
    if not extras.is_product_code(code):
        return {"type": "text", **run_search(code, "qr", speak=body.speak)}
    found = extras.lookup_barcode(code)
    name = found["name"] if found else ""
    params = {"keyword_ja": code, "keyword_en": name or f"barcode {code}", "min_price": None, "max_price": None, "sort": "standard"}
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[barcode] {code}", json.dumps(params, ensure_ascii=False), "barcode", 0))
    lang = "en" if body.speak == "auto" else body.speak
    said = (f"Found {name}. " if name else "") + "Searching Rakuten for this barcode."
    tr = extras.translate(said, "en", lang) if lang != "en" else None
    return {"type": "product", "id": cur.lastrowid, "code": code, "product": found, "params": params, "parser": "barcode",
            "ms": 0, "device": DEVICE, "rakuten_url": extras.code_url(code),
            "name_url": rakuten_url({**params, "keyword_ja": name}) if name else None,
            "speech": {"text": tr or said, "lang": extras.voice_tag(lang if tr else "en")}}


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    if not db_one("SELECT 1 FROM searches WHERE id = ?", (body.search_id,)):
        raise HTTPException(404, "unknown search")
    db_exec("INSERT INTO feedback (ts, search_id, correct, note) VALUES (?, ?, ?, ?)",
            (time.time(), body.search_id, int(body.correct), body.note.strip()[:300]))
    return {"ok": True}


@app.get("/api/stats")
def stats():
    searches = db_one("SELECT COUNT(*) FROM searches")[0]
    by_model = db_one("SELECT COUNT(*) FROM searches WHERE parser = 'model'")[0]
    fb, good = db_one("SELECT COUNT(*), COALESCE(SUM(correct), 0) FROM feedback")
    return {"searches": searches, "model_searches": by_model, "feedback": fb,
            "correct_share": round(good / fb, 3) if fb else None}


@app.get("/config.json")
def config():
    return JSONResponse({"backend": ""}, headers={"Cache-Control": "no-store"})


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
