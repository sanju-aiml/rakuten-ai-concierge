"""
Kaimono AI backend: FastAPI + our fine-tuned query parser (7B on a GPU, 3B on CPU) + SQLite.

Endpoints
  GET  /api/health      model status + which extra features are ready
  POST /api/parse       {"text": "...", "speak": "auto"} any language -> Rakuten search params from our model
  POST /api/transcribe  form: audio=<recording>, lang=auto|te|ta|ja...  speech in any language -> text -> search
  POST /api/image       form: image=<photo>, hint="under 3000 yen"  item recognition -> search
  POST /api/barcode     {"code": "4901234567890", "format": "ean_13"}  JAN/EAN/UPC or QR -> product + search
  POST /api/feedback    {"search_id": 1, "correct": true, "note": ""}
  GET  /api/stats       searches served, feedback, share marked correct
  GET  /                the website (frontend/index.html)

Env: MODEL_ID (full model or LoRA adapter repo, local path ok), FALLBACK_MODEL_ID, DB_PATH, FRONTEND_DIR
Run: uvicorn app:app --host 0.0.0.0 --port 8000
"""

import json
import secrets
from collections import OrderedDict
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
from brands import BRAND_BY_EN, add_brand, find_brand, public as brand_public
from shopping_parser import PRODUCTS, SYSTEM_PROMPT, _find_budget, _find_sort, parse_model_output, rule_parse

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = os.environ.get("MODEL_ID", "").strip()
FALLBACK_MODEL_ID = os.environ.get("FALLBACK_MODEL_ID", "").strip()
DB_PATH = os.environ.get("DB_PATH", os.path.join(HERE, "kaimono.db"))
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", os.path.join(HERE, "..", "frontend"))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
_model, _tokenizer, DEVICE = None, None, "none"
MODEL_STATUS = "rule-based parser (no MODEL_ID set)"
MODEL_LABEL = ""          # "7B" / "3B", shown on the website
_gen_lock = threading.Lock()


def _load_model(mid):
    """Full model, or a LoRA adapter repo on top of its base. 7B / adapters load in 4-bit on the GPU (fits a T4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = None
    try:
        from peft import PeftConfig
        base = PeftConfig.from_pretrained(mid).base_model_name_or_path
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(mid)
    name = (base or mid).lower()
    big = any(x in name for x in ("7b", "8b", "14b")) or os.environ.get("LOAD_4BIT") == "1"
    if torch.cuda.is_available():
        if big:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(base or mid, quantization_config=q, device_map={"": 0})
        else:
            model = AutoModelForCausalLM.from_pretrained(base or mid, dtype=torch.float16).to("cuda")
        device = "GPU"
    else:
        if big:
            raise RuntimeError("a 7B model needs a GPU")
        torch.set_num_threads(os.cpu_count() or 2)
        model = AutoModelForCausalLM.from_pretrained(base or mid, dtype=torch.bfloat16)
        device = "CPU"
    if base:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, mid)
    model.eval()
    size = re.search(r"(\d+(?:\.\d+)?)b\b", name.replace("-", " ").replace("_", " "))
    return model, tok, device, (size.group(1).upper() + "B") if size else ""


for _mid in [m for m in (MODEL_ID, FALLBACK_MODEL_ID) if m]:
    try:
        _model, _tokenizer, DEVICE, MODEL_LABEL = _load_model(_mid)
        MODEL_STATUS = f"fine-tuned model {_mid}"
        break
    except Exception as exc:  # try the fallback, else keep serving with the rule parser
        _model, _tokenizer = None, None
        MODEL_STATUS = f"model failed to load ({exc.__class__.__name__}: {str(exc)[:120]}); rule-based parser"
        print("Model load failed:", _mid, exc)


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


_cache, _cache_lock = OrderedDict(), threading.Lock()   # same request again -> instant answer


def _key(text):
    return " ".join(text.lower().split())


def cached(text):
    with _cache_lock:
        return _cache.get(_key(text))


def understand(text):
    hit = cached(text)
    if hit:
        return hit
    if _model is not None:
        params = model_parse(text)
        if params:
            with _cache_lock:
                _cache[_key(text)] = (params, "model")
                while len(_cache) > 1000:
                    _cache.popitem(last=False)
            return params, "model"
        return rule_parse(text), "rules-fallback"
    return rule_parse(text), "rules"


# On CPU the 3B model needs 20-60 s. Quick mode answers at once with the rule parser, then our model checks the
# request in the background and the website swaps in its answer (GET /api/result/<job>). On a GPU it answers directly.
QUICK = os.environ.get("QUICK_MODE", "auto")
_jobs, _jobs_lock = {}, threading.Lock()


def quick_mode():
    return _model is not None and (QUICK == "on" or (QUICK == "auto" and DEVICE == "CPU"))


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
    return {"ok": True, "model": MODEL_STATUS, "model_label": MODEL_LABEL, "device": DEVICE, "live_model": _model is not None,
            **extras.status()}


ORDER_WORDS = {"+itemPrice": "cheapest first", "-itemPrice": "most expensive first", "-reviewAverage": "best rated first",
               "-reviewCount": "most reviewed first", "-updateTimestamp": "newest first"}


PRODUCT_JA = {p[0]: p[1] for p in PRODUCTS}
PRODUCT_CAT = {p[0]: p[3] for p in PRODUCTS}
_BY_LENGTH = sorted(PRODUCT_JA, key=len, reverse=True)


def search_link(ja):
    return rakuten_url({"keyword_ja": ja, "min_price": None, "max_price": None, "sort": "standard"})


def product_of(keyword_en):
    k = keyword_en.lower()
    return next((p for p in _BY_LENGTH if k.endswith(p) or f" {p} " in f" {k} "), None)


def related_products(product_en, k=5):
    if not product_en:
        return []
    if extras.READY["vision"]:
        return [(n["en"], n["ja"]) for n in extras.nearest_products(product_en, k=k, skip={product_en})]
    cat = PRODUCT_CAT.get(product_en)
    return [(p, PRODUCT_JA[p]) for p in PRODUCT_JA if PRODUCT_CAT[p] == cat and p != product_en][:k]


def enrich(params, parser, text, text_en, brand=None):
    """Brand, a result that is never empty, related items and a broader link (so a search never ends at 0 results)."""
    text_en = text_en or text
    brand = brand or find_brand(text_en, text)
    info = {"brand": brand_public(brand)}
    if params:
        params = add_brand(params, brand)
    elif text.strip():
        lo, hi = _find_budget(text_en)
        sort = _find_sort(text_en)
        if brand:
            params, parser = {"keyword_ja": brand["ja"], "keyword_en": brand["en"], "min_price": lo, "max_price": hi,
                              "sort": sort}, "brand"
        else:
            near = extras.nearest_products(text_en, k=3)
            close = 0.78 if extras.READY["vision"] else 0.72          # CLIP meaning vs. spelling similarity
            if near and near[0]["score"] >= close:
                params, parser = {"keyword_ja": near[0]["ja"], "keyword_en": near[0]["en"], "min_price": lo, "max_price": hi,
                                  "sort": sort}, "nearest"
            else:
                info["suggestions"] = [{"en": n["en"], "ja": n["ja"], "url": search_link(n["ja"])} for n in near]
            mine = extras.translate(text_en, "en", "ja") if text_en.isascii() else text
            info["exact_url"] = search_link((mine or text)[:60])          # the user's own words, as written
            if not params:
                params, parser = {"keyword_ja": (mine or text)[:40], "keyword_en": text_en[:60], "min_price": lo,
                                  "max_price": hi, "sort": sort}, "as-written"
    if not params:
        return None, parser, info
    product = product_of(params["keyword_en"])
    related = []
    if brand:
        info["brand_url"] = search_link(brand["ja"])
        related += [(f"{brand['en']} {p}", f"{brand['ja']} {PRODUCT_JA[p]}") for p in brand["products"]
                    if p != product and p in PRODUCT_JA]
    related += [(n["en"], n["ja"]) for n in info.pop("suggestions", [])]
    related += [(en, ja) for en, ja in related_products(product)]
    seen, info["related"] = set(), []
    for en, ja in related:
        if ja not in seen and ja != params["keyword_ja"]:
            seen.add(ja)
            info["related"].append({"en": en, "ja": ja, "url": search_link(ja)})
    info["related"] = info["related"][:6]
    core = PRODUCT_JA.get(product) or params["keyword_ja"].split()[-1]
    if brand and brand["ja"] not in core:
        core = f"{brand['ja']} {core}"
    broad = search_link(core)
    if broad != rakuten_url(params) and parser != "as-written":
        info["broad_url"] = broad
    if info.get("exact_url") == rakuten_url(params):
        info.pop("exact_url")
    return params, parser, info


def speech_for(params, lang, prefix="", parser=""):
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
    if parser == "nearest":
        prefix += "I could not find that exactly, so here is the closest match. "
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
    job, was_cached = None, cached(text_en) is not None
    if quick_mode() and not was_cached:
        params, parser = rule_parse(text_en), "rules-quick"
        job = secrets.token_hex(8)
    else:
        params, parser = understand(text_en)
    params, parser, info = enrich(params, parser, text, text_en)
    ms = int((time.time() - start) * 1000)
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[{source}:{lang}] {text}", json.dumps(params, ensure_ascii=False) if params else None, parser, ms))
    voice_lang = lang if speak == "auto" else speak
    out = {"id": cur.lastrowid, "params": params, "parser": parser, "ms": ms, "device": DEVICE, "model_label": MODEL_LABEL,
           "rakuten_url": rakuten_url(params) if params else None, "lang": lang, "text": text,
           "text_en": text_en if translated else None, "speech": speech_for(params, voice_lang, parser=parser),
           "cached": was_cached, **info, **(extra or {})}
    if job:
        with _jobs_lock:
            for old in [k for k, v in _jobs.items() if time.time() - v["t"] > 900]:
                del _jobs[old]
            _jobs[job] = {"t": time.time(), "done": False}
        threading.Thread(target=_finish, args=(job, out, text, text_en, voice_lang, start), daemon=True).start()
        out["pending"] = job
    return out


def _finish(job, quick, text, text_en, voice_lang, start):
    info = {}
    try:
        params, parser = understand(text_en)
        if parser != "model":                         # the model added nothing: keep the quick answer as it was
            params, parser = quick["params"], quick["parser"]
        else:
            params, parser, info = enrich(params, parser, text, text_en)
    except Exception:
        params, parser = quick["params"], "rules-fallback"
    ms = int((time.time() - start) * 1000)
    db_exec("UPDATE searches SET params = ?, parser = ?, ms = ? WHERE id = ?",
            (json.dumps(params, ensure_ascii=False) if params else None, parser, ms, quick["id"]))
    same = params == quick["params"]
    res = {**quick, **info, "params": params, "parser": parser, "ms": ms, "rakuten_url": rakuten_url(params) if params else None,
           "speech": quick["speech"] if same else speech_for(params, voice_lang, parser=parser), "changed": not same}
    res.pop("pending", None)
    with _jobs_lock:
        _jobs[job] = {"t": time.time(), "done": True, "result": res}


@app.get("/api/result/{job}")
def result(job: str):
    with _jobs_lock:
        j = _jobs.get(job)
    if not j:
        raise HTTPException(404, "unknown or expired job")
    return {"done": True, **j["result"]} if j["done"] else {"done": False}


@app.post("/api/parse")
def parse(body: ParseIn):
    text = body.text.strip()[:300]
    if not text:
        raise HTTPException(400, "empty request")
    if extras.is_product_code(text):
        return barcode(BarcodeIn(code=text, format="typed", speak=body.speak))
    return run_search(text, "text", speak=body.speak)


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...), speak: str = Form("auto"), lang: str = Form("auto")):
    if not extras.READY["voice"]:
        raise HTTPException(503, "voice model is still loading" if "voice" not in extras.ERRORS else extras.ERRORS["voice"])
    data = await audio.read()
    if len(data) > 8_000_000:
        raise HTTPException(413, "recording too long")
    try:
        heard = extras.transcribe(data, None if lang == "auto" else lang)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not heard["text"]:
        raise HTTPException(400, "I could not hear any words, please try again")
    return run_search(heard["text"], "voice", lang_hint=heard["lang"], speak=speak, text_en=heard["text_en"],
                      extra={"lang_prob": heard.get("lang_prob"), "lang_chosen": lang != "auto"})


@app.post("/api/image")
async def image(image: UploadFile = File(...), hint: str = Form(""), speak: str = Form("auto")):
    if not extras.READY["vision"]:
        raise HTTPException(503, "vision model is still loading" if "vision" not in extras.ERRORS else extras.ERRORS["vision"])
    data = await image.read()
    if len(data) > 12_000_000:
        raise HTTPException(413, "image too large")
    try:
        labels, seen_brands = extras.classify_image(data, with_brands=True)
    except Exception as e:
        raise HTTPException(400, f"could not read the image ({e.__class__.__name__})")
    best = labels[0]
    hint_en = extras.to_english(hint)[0] if hint.strip() else ""
    lo, hi = _find_budget(hint_en) if hint_en else (None, None)
    params = {"keyword_ja": best["ja"], "keyword_en": best["en"], "min_price": lo, "max_price": hi,
              "sort": _find_sort(hint_en) if hint_en else "standard"}
    seen_brand = BRAND_BY_EN[seen_brands[0]["en"]] if seen_brands and seen_brands[0]["score"] >= 0.5 else None
    brand = seen_brand or find_brand(hint_en, hint)        # a clearly visible logo wins over words in the hint
    params, _, info = enrich(params, "vision", "", "", brand=brand)
    info["brand_guesses"] = [dict(brand_public(BRAND_BY_EN[b["en"]]), score=b["score"]) for b in seen_brands]
    lang = extras.detect_lang(hint) if hint.strip() else "en"
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[image] {best['en']} {best['score']} {hint}", json.dumps(params, ensure_ascii=False), "vision", 0))
    sure = "" if best["score"] >= 0.35 else "I am not fully sure. "
    seen = f"This looks like {brand['en'] + ' ' if brand else ''}{best['en']}. {sure}"
    return {"id": cur.lastrowid, "params": params, "parser": "vision", "ms": 0, "device": DEVICE, "labels": labels,
            "rakuten_url": rakuten_url(params), "lang": lang, "text": hint, "text_en": None, **info,
            "speech": speech_for(params, lang if speak == "auto" else speak, prefix=seen)}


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
    brand = find_brand(found.get("brand", ""), name) if found else None
    params = {"keyword_ja": code, "keyword_en": name or f"barcode {code}", "min_price": None, "max_price": None, "sort": "standard"}
    info = {"brand": brand_public(brand)}
    if brand:
        info["brand_url"] = search_link(brand["ja"])
        info["related"] = [{"en": f"{brand['en']} {p}", "ja": f"{brand['ja']} {PRODUCT_JA[p]}",
                            "url": search_link(f"{brand['ja']} {PRODUCT_JA[p]}")} for p in brand["products"] if p in PRODUCT_JA][:6]
    if not found:
        info["tip"] = "This code is not in the open product databases. Tap Identify item to recognise it from the camera."
    cur = db_exec("INSERT INTO searches (ts, text, params, parser, ms) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), f"[barcode] {code}", json.dumps(params, ensure_ascii=False), "barcode", 0))
    lang = "en" if body.speak == "auto" else body.speak
    said = (f"Found {name}. " if name else "") + "Searching Rakuten for this barcode."
    tr = extras.translate(said, "en", lang) if lang != "en" else None
    return {"type": "product", "id": cur.lastrowid, "code": code, "product": found, "params": params, "parser": "barcode",
            "ms": 0, "device": DEVICE, "rakuten_url": extras.code_url(code), **info,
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
