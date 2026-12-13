"""
Kaimono AI extras: any-language text, voice and images.

  Languages  script detection + langid, NLLB-200 translation (to English for our model, and back for voice-over)
  Voice      Whisper: detects the spoken language, transcribes it and translates it to English
  Vision     CLIP zero-shot item recognition over our product vocabulary + common items
  Barcodes   JAN/EAN/UPC lookup (Open Food Facts, UPCitemdb) and QR text/URLs

These use pretrained open models (they are not our fine-tuned model):
  openai/whisper-small (MIT), facebook/nllb-200-distilled-600M (CC-BY-NC-4.0), openai/clip-vit-base-patch16 (MIT).
Override with WHISPER_ID, NLLB_ID, CLIP_ID (for example a CLIP fine-tuned with training/train_image_clip.py).
Everything loads in a background thread; /api/health reports what is ready.
"""

import io
import json
import os
import re
import subprocess
import threading
import traceback
import urllib.parse
import urllib.request

import numpy as np

from shopping_parser import PRODUCTS

WHISPER_ID = os.environ.get("WHISPER_ID", "openai/whisper-small")
NLLB_ID = os.environ.get("NLLB_ID", "facebook/nllb-200-distilled-600M")
CLIP_ID = os.environ.get("CLIP_ID", "openai/clip-vit-base-patch16")

READY = {"translate": False, "voice": False, "vision": False}
ERRORS = {}
_lock = threading.Lock()
_m = {}

# iso code: (NLLB code, BCP-47 voice tag, name)
LANGS = {
    "en": ("eng_Latn", "en-US", "English"), "ja": ("jpn_Jpan", "ja-JP", "日本語"), "te": ("tel_Telu", "te-IN", "తెలుగు"),
    "hi": ("hin_Deva", "hi-IN", "हिन्दी"), "ta": ("tam_Taml", "ta-IN", "தமிழ்"), "kn": ("kan_Knda", "kn-IN", "ಕನ್ನಡ"),
    "ml": ("mal_Mlym", "ml-IN", "മലയാളം"), "bn": ("ben_Beng", "bn-IN", "বাংলা"), "mr": ("mar_Deva", "mr-IN", "मराठी"),
    "gu": ("guj_Gujr", "gu-IN", "ગુજરાતી"), "pa": ("pan_Guru", "pa-IN", "ਪੰਜਾਬੀ"), "ur": ("urd_Arab", "ur-PK", "اردو"),
    "zh": ("zho_Hans", "zh-CN", "中文"), "ko": ("kor_Hang", "ko-KR", "한국어"), "th": ("tha_Thai", "th-TH", "ไทย"),
    "vi": ("vie_Latn", "vi-VN", "Tiếng Việt"), "id": ("ind_Latn", "id-ID", "Bahasa Indonesia"), "es": ("spa_Latn", "es-ES", "Español"),
    "fr": ("fra_Latn", "fr-FR", "Français"), "de": ("deu_Latn", "de-DE", "Deutsch"), "it": ("ita_Latn", "it-IT", "Italiano"),
    "pt": ("por_Latn", "pt-BR", "Português"), "ru": ("rus_Cyrl", "ru-RU", "Русский"), "ar": ("arb_Arab", "ar-SA", "العربية"),
    "tr": ("tur_Latn", "tr-TR", "Türkçe"),
}

SCRIPTS = [  # (regex, language)
    (r"[぀-ヿ]", "ja"), (r"[가-힯]", "ko"), (r"[一-鿿]", "zh"), (r"[ఀ-౿]", "te"),
    (r"[஀-௿]", "ta"), (r"[ಀ-೿]", "kn"), (r"[ഀ-ൿ]", "ml"), (r"[ঀ-৿]", "bn"),
    (r"[઀-૿]", "gu"), (r"[਀-੿]", "pa"), (r"[ऀ-ॿ]", "hi"), (r"[฀-๿]", "th"),
    (r"[؀-ۿ]", "ar"), (r"[Ѐ-ӿ]", "ru"),
]


def detect_lang(text):
    """Script first (reliable for Indian and Asian languages), then langid for Latin-script languages.
    Plain ASCII counts as English: our model already reads English and romanized Telugu/Hindi."""
    for pattern, lang in SCRIPTS:
        if re.search(pattern, text):
            return lang
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & ROMANIZED_INDIAN:          # "naku 3000 lopu matcha kavali": our model reads this directly
        return "en"
    try:
        from langid.langid import LanguageIdentifier, model
        ident = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        ident.set_languages(["en", "es", "fr", "de", "it", "pt", "id", "vi", "tr"])
        lang, prob = ident.classify(text)
        ascii_only = all(ord(c) < 128 for c in text)
        if lang != "en" and (prob >= 0.95 if ascii_only else prob >= 0.6) and len(words) >= 3:
            return lang
    except Exception:
        pass
    return "en"


ROMANIZED_INDIAN = set("""naku nenu kavali kavalenu kaavali lopu chupinchu chupinchandi kosam undi unna ivvu konali kontanu
baagundi manchi takkuva ekkuva dhara mujhe chahiye dikhao dikha sabse wala wali liye kharidna sasta saste mehenga
accha acchi bhai yaar""".split())


def voice_tag(lang):
    return LANGS.get(lang, LANGS["en"])[1]


# ----------------------------------------------------------------------------- loading
def _device():
    import torch
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"   # Kaggle 2x T4: extras on the second GPU
    return dev, torch.float16


def _load_translator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    dev, dtype = _device()
    _m["nllb_tok"] = AutoTokenizer.from_pretrained(NLLB_ID)
    _m["nllb"] = AutoModelForSeq2SeqLM.from_pretrained(NLLB_ID, dtype=dtype).to(dev).eval()
    READY["translate"] = True


def _load_whisper():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    dev, dtype = _device()
    _m["wproc"] = WhisperProcessor.from_pretrained(WHISPER_ID)
    _m["whisper"] = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID, dtype=dtype).to(dev).eval()
    READY["voice"] = True


def _load_clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev, dtype = _device()
    _m["cproc"] = CLIPProcessor.from_pretrained(CLIP_ID)
    _m["clip"] = CLIPModel.from_pretrained(CLIP_ID, dtype=dtype).to(dev).eval()
    labels = vision_labels()
    with torch.no_grad():
        feats = []
        for i in range(0, len(labels), 64):
            batch = [f"a photo of {lab[0]}, a product" for lab in labels[i:i + 64]]
            t = _m["cproc"](text=batch, return_tensors="pt", padding=True).to(dev)
            feats.append(_features(_m["clip"].get_text_features(**t)).float())
        f = torch.cat(feats)
    _m["clip_labels"] = labels
    _m["clip_text"] = f / f.norm(dim=-1, keepdim=True)
    READY["vision"] = True


def load_all():
    for name, fn in (("translate", _load_translator), ("voice", _load_whisper), ("vision", _load_clip)):
        try:
            fn()
        except Exception as e:  # one feature failing must not stop the others
            ERRORS[name] = f"{e.__class__.__name__}: {str(e)[:200]}"
            traceback.print_exc()


def start_background_loading():
    if os.environ.get("KAIMONO_EXTRAS", "1") != "0":
        threading.Thread(target=load_all, daemon=True).start()


def status():
    return {"features": dict(READY), "errors": dict(ERRORS),
            "languages": {k: v[2] for k, v in LANGS.items()}}


def _features(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out   # transformers 5 returns an output object


# ----------------------------------------------------------------------------- translation
def translate(text, src, tgt):
    if src == tgt or not text.strip():
        return text
    if not READY["translate"] or src not in LANGS or tgt not in LANGS:
        return None
    import torch
    tok, model = _m["nllb_tok"], _m["nllb"]
    with _lock, torch.no_grad():
        tok.src_lang = LANGS[src][0]
        enc = tok(text[:400], return_tensors="pt").to(model.device)
        out = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(LANGS[tgt][0]), max_new_tokens=160, num_beams=2)
    return tok.batch_decode(out, skip_special_tokens=True)[0].strip()


def to_english(text, lang=None):
    """Returns (english_text, detected_language, translated?)."""
    lang = lang if lang in LANGS else detect_lang(text)
    if lang == "en":
        return text, "en", False
    en = translate(text, lang, "en")
    return (en, lang, True) if en else (text, lang, False)


# ----------------------------------------------------------------------------- voice
def decode_audio(data):
    """Any browser recording (webm/ogg/mp4/wav) -> 16 kHz mono float32, at most 30 s."""
    proc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-t", "30", "-ac", "1", "-ar", "16000",
                           "-f", "f32le", "pipe:1"], input=data, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError("could not read the recording: " + proc.stderr.decode(errors="replace")[-200:])
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe(data):
    """Returns {"text": original words, "lang": iso code, "text_en": English}."""
    import torch
    audio = decode_audio(data)
    if len(audio) < 1600:
        raise ValueError("the recording is too short")
    proc, model = _m["wproc"], _m["whisper"]
    feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(model.device, model.dtype)
    with _lock, torch.no_grad():
        lang = "en"
        try:
            tok = proc.tokenizer.convert_ids_to_tokens(model.detect_language(feats).tolist())[0]
            lang = tok.strip("<|>") or "en"
        except Exception:
            pass
        text = proc.batch_decode(model.generate(feats, task="transcribe", language=lang, max_new_tokens=200),
                                 skip_special_tokens=True)[0].strip()
        text_en = text if lang == "en" else proc.batch_decode(
            model.generate(feats, task="translate", language=lang, max_new_tokens=200), skip_special_tokens=True)[0].strip()
    return {"text": text, "lang": lang, "text_en": text_en}


# ----------------------------------------------------------------------------- vision
EXTRA_ITEMS = [  # common things people photograph, beyond the trained vocabulary: (english, japanese)
    ("smartphone", "スマートフォン"), ("eyeglasses", "メガネ"), ("bottle", "ボトル"), ("cup", "カップ"), ("plate", "皿"),
    ("bowl", "ボウル"), ("spoon", "スプーン"), ("fork", "フォーク"), ("scissors", "ハサミ"), ("stapler", "ホッチキス"),
    ("pencil", "鉛筆"), ("eraser", "消しゴム"), ("ruler", "定規"), ("book", "本"), ("magazine", "雑誌"),
    ("television", "テレビ"), ("refrigerator", "冷蔵庫"), ("washing machine", "洗濯機"), ("clothes iron", "アイロン"),
    ("ceiling light", "シーリングライト"), ("clock", "時計"), ("alarm clock", "目覚まし時計"), ("mirror", "鏡"),
    ("towel", "タオル"), ("bath towel", "バスタオル"), ("slippers", "スリッパ"), ("sandals", "サンダル"),
    ("boots", "ブーツ"), ("dress", "ワンピース"), ("skirt", "スカート"), ("shirt", "シャツ"), ("sweater", "セーター"),
    ("jacket", "ジャケット"), ("shorts", "ショートパンツ"), ("necktie", "ネクタイ"), ("belt", "ベルト"),
    ("handbag", "ハンドバッグ"), ("tote bag", "トートバッグ"), ("earrings", "ピアス"), ("necklace", "ネックレス"),
    ("ring", "指輪"), ("hair clip", "ヘアクリップ"), ("comb", "くし"), ("hairbrush", "ヘアブラシ"), ("toothpaste", "歯磨き粉"),
    ("razor", "カミソリ"), ("nail clippers", "爪切り"), ("cosmetics", "化粧品"), ("foundation makeup", "ファンデーション"),
    ("hand cream", "ハンドクリーム"), ("vitamins", "ビタミン"), ("first aid kit", "救急箱"), ("thermometer", "体温計"),
    ("baby bottle", "哺乳瓶"), ("stuffed toy", "ぬいぐるみ"), ("doll", "人形"), ("toy car", "ミニカー"), ("ball", "ボール"),
    ("soccer ball", "サッカーボール"), ("basketball", "バスケットボール"), ("tennis racket", "テニスラケット"),
    ("badminton racket", "バドミントンラケット"), ("cricket bat", "クリケットバット"), ("skateboard", "スケートボード"),
    ("guitar", "ギター"), ("keyboard piano", "電子ピアノ"), ("headset microphone", "マイク"), ("video game console", "ゲーム機"),
    ("drone", "ドローン"), ("projector", "プロジェクター"), ("router modem", "モデム"), ("smart speaker", "スマートスピーカー"),
    ("electric toothbrush head", "替えブラシ"), ("light switch", "スイッチ"), ("power strip", "電源タップ"),
    ("flashlight", "懐中電灯"), ("toolbox", "工具箱"), ("screwdriver", "ドライバー 工具"), ("hammer", "ハンマー"),
    ("drill", "電動ドリル"), ("gardening tools", "園芸用品"), ("plant pot", "植木鉢"), ("houseplant", "観葉植物"),
    ("vase", "花瓶"), ("candle", "キャンドル"), ("picture frame", "フォトフレーム"), ("rug", "ラグ"), ("cushion", "クッション"),
    ("laundry basket", "洗濯かご"), ("hanger", "ハンガー"), ("shoe rack", "靴箱"), ("bicycle light", "自転車ライト"),
    ("car accessory", "カー用品"), ("dog toy", "犬 おもちゃ"), ("cat toy", "猫 おもちゃ"), ("aquarium", "水槽"),
    ("fruit", "果物"), ("apple", "りんご"), ("banana", "バナナ"), ("orange", "みかん"), ("strawberry", "いちご"),
    ("grapes", "ぶどう"), ("melon", "メロン"), ("vegetables", "野菜"), ("meat", "肉"), ("fish", "魚"), ("eggs", "卵"),
    ("bread", "パン"), ("cake", "ケーキ"), ("cookies", "クッキー"), ("candy", "飴"), ("ice cream", "アイスクリーム"),
    ("juice", "ジュース"), ("milk", "牛乳"), ("yogurt", "ヨーグルト"), ("cheese", "チーズ"), ("coffee", "コーヒー"),
    ("tea bags", "ティーバッグ"), ("soy sauce", "醤油"), ("curry", "カレー"), ("spices", "スパイス"), ("olive oil", "オリーブオイル"),
    ("pasta", "パスタ"), ("cereal", "シリアル"), ("nuts", "ナッツ"), ("dried fruit", "ドライフルーツ"),
]


def vision_labels():
    """(english label, japanese keyword, category or '') for every class CLIP chooses from."""
    out = [(p[0], p[1], p[3]) for p in PRODUCTS]
    seen = {p[0] for p in PRODUCTS}
    out += [(en, ja, "") for en, ja in EXTRA_ITEMS if en not in seen]
    return out


def classify_image(data, k=3):
    import torch
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((640, 640))
    proc, model = _m["cproc"], _m["clip"]
    with _lock, torch.no_grad():
        px = proc(images=img, return_tensors="pt").to(model.device)
        f = _features(model.get_image_features(pixel_values=px["pixel_values"].to(model.dtype))).float()
        f = f / f.norm(dim=-1, keepdim=True)
        probs = (100.0 * f @ _m["clip_text"].T).softmax(dim=-1)[0]
        top = probs.topk(k)
    labels = _m["clip_labels"]
    return [{"en": labels[i][0], "ja": labels[i][1], "known": bool(labels[i][2]), "score": round(float(s), 3)}
            for s, i in zip(top.values.tolist(), top.indices.tolist())]


# ----------------------------------------------------------------------------- barcodes
def _get_json(url, timeout=6):
    req = urllib.request.Request(url, headers={"User-Agent": "KaimonoAI/1.0 (demo; contact via GitHub)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def lookup_barcode(code):
    """Product name for a JAN/EAN/UPC code from open databases. Returns dict or None."""
    try:
        d = _get_json(f"https://world.openfoodfacts.org/api/v2/product/{code}.json?fields=product_name,brands,image_front_small_url")
        p = d.get("product") or {}
        if d.get("status") == 1 and p.get("product_name"):
            return {"name": p["product_name"], "brand": p.get("brands", ""), "image": p.get("image_front_small_url", ""),
                    "source": "Open Food Facts"}
    except Exception:
        pass
    try:
        d = _get_json(f"https://api.upcitemdb.com/prod/trial/lookup?upc={code}")
        items = d.get("items") or []
        if items:
            it = items[0]
            return {"name": it.get("title", ""), "brand": it.get("brand", ""), "image": (it.get("images") or [""])[0],
                    "source": "UPCitemdb"}
    except Exception:
        pass
    return None


def is_product_code(text):
    return bool(re.fullmatch(r"\d{8}|\d{12,14}", text.strip()))


def code_url(code):
    return "https://search.rakuten.co.jp/search/mall/" + urllib.parse.quote(code.strip()) + "/"
