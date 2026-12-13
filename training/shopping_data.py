"""
Shopping query parser for the Rakuten Ichiba AI Concierge.

Turns an English shopping request such as
    "cheapest wireless earbuds under ¥5,000"
into Rakuten Ichiba Item Search parameters:
    {"keyword_ja": "ワイヤレス イヤホン", "keyword_en": "wireless earbuds",
     "min_price": null, "max_price": 5000, "sort": "+itemPrice"}

The same vocabulary is used in two places:
  1. rule_parse()          -> a simple rule-based parser (fallback in the app)
  2. generate_examples()   -> synthetic training data for our own fine-tuned model
"""

import json
import random
import re

SYSTEM_PROMPT = (
    "You convert a shopping request into Rakuten Ichiba search parameters. "
    "Reply with one JSON object only, with keys: keyword_ja, keyword_en, "
    "min_price, max_price, sort."
)

VALID_SORTS = [
    "standard",
    "+itemPrice",
    "-itemPrice",
    "-reviewAverage",
    "-reviewCount",
    "-updateTimestamp",
]

# ---------------------------------------------------------------------------
# Vocabulary: (english, japanese, typical price in yen, category)
# ---------------------------------------------------------------------------
PRODUCTS = [
    # kitchen
    ("rice cooker", "炊飯器", 12000, "kitchen"),
    ("electric kettle", "電気ケトル", 4000, "kitchen"),
    ("coffee maker", "コーヒーメーカー", 8000, "kitchen"),
    ("toaster", "トースター", 6000, "kitchen"),
    ("microwave", "電子レンジ", 20000, "kitchen"),
    ("air fryer", "ノンフライヤー", 10000, "kitchen"),
    ("blender", "ミキサー", 6000, "kitchen"),
    ("frying pan", "フライパン", 3000, "kitchen"),
    ("pot", "鍋", 4000, "kitchen"),
    ("kitchen knife", "包丁", 5000, "kitchen"),
    ("cutting board", "まな板", 2000, "kitchen"),
    ("lunch box", "弁当箱", 2000, "kitchen"),
    ("water bottle", "水筒", 2500, "kitchen"),
    ("tumbler", "タンブラー", 2500, "kitchen"),
    ("mug", "マグカップ", 1500, "kitchen"),
    ("chopsticks", "箸", 1000, "kitchen"),
    # home appliances
    ("vacuum cleaner", "掃除機", 20000, "appliance"),
    ("robot vacuum", "ロボット掃除機", 40000, "appliance"),
    ("air purifier", "空気清浄機", 25000, "appliance"),
    ("humidifier", "加湿器", 6000, "appliance"),
    ("dehumidifier", "除湿機", 20000, "appliance"),
    ("electric fan", "扇風機", 6000, "appliance"),
    ("heater", "ヒーター", 8000, "appliance"),
    ("electric blanket", "電気毛布", 4000, "appliance"),
    ("hair dryer", "ドライヤー", 8000, "appliance"),
    ("electric toothbrush", "電動歯ブラシ", 6000, "appliance"),
    ("electric shaver", "電気シェーバー", 10000, "appliance"),
    ("kotatsu", "こたつ", 20000, "appliance"),
    ("massager", "マッサージ器", 8000, "appliance"),
    ("bathroom scale", "体重計", 4000, "appliance"),
    # electronics
    ("headphones", "ヘッドホン", 10000, "electronics"),
    ("earbuds", "イヤホン", 6000, "electronics"),
    ("speaker", "スピーカー", 6000, "electronics"),
    ("smartwatch", "スマートウォッチ", 15000, "electronics"),
    ("power bank", "モバイルバッテリー", 4000, "electronics"),
    ("phone case", "スマホケース", 2000, "electronics"),
    ("charger", "充電器", 3000, "electronics"),
    ("usb cable", "USBケーブル", 1500, "electronics"),
    ("laptop", "ノートパソコン", 80000, "electronics"),
    ("mouse", "マウス", 3000, "electronics"),
    ("gaming mouse", "ゲーミングマウス", 6000, "electronics"),
    ("keyboard", "キーボード", 6000, "electronics"),
    ("monitor", "モニター", 25000, "electronics"),
    ("webcam", "ウェブカメラ", 5000, "electronics"),
    ("printer", "プリンター", 15000, "electronics"),
    ("tablet", "タブレット", 40000, "electronics"),
    ("camera", "カメラ", 60000, "electronics"),
    ("tripod", "三脚", 4000, "electronics"),
    ("sd card", "SDカード", 3000, "electronics"),
    ("usb flash drive", "USBメモリ", 2000, "electronics"),
    ("external hard drive", "外付けHDD", 10000, "electronics"),
    ("wifi router", "無線LANルーター", 10000, "electronics"),
    ("batteries", "電池", 1000, "electronics"),
    ("extension cord", "延長コード", 1500, "electronics"),
    ("game controller", "コントローラー", 6000, "electronics"),
    # clothing and accessories
    ("sneakers", "スニーカー", 8000, "clothing"),
    ("running shoes", "ランニングシューズ", 10000, "clothing"),
    ("rain boots", "レインブーツ", 4000, "clothing"),
    ("down jacket", "ダウンジャケット", 15000, "clothing"),
    ("coat", "コート", 15000, "clothing"),
    ("t-shirt", "Tシャツ", 2000, "clothing"),
    ("hoodie", "パーカー", 4000, "clothing"),
    ("jeans", "ジーンズ", 6000, "clothing"),
    ("socks", "靴下", 1000, "clothing"),
    ("pajamas", "パジャマ", 3000, "clothing"),
    ("gloves", "手袋", 2000, "clothing"),
    ("scarf", "マフラー", 3000, "clothing"),
    ("hat", "帽子", 3000, "clothing"),
    ("sunglasses", "サングラス", 4000, "clothing"),
    ("backpack", "リュック", 6000, "clothing"),
    ("suitcase", "スーツケース", 15000, "clothing"),
    ("umbrella", "傘", 2500, "clothing"),
    ("wallet", "財布", 8000, "clothing"),
    ("wristwatch", "腕時計", 15000, "clothing"),
    ("yukata", "浴衣", 6000, "clothing"),
    ("kimono", "着物", 30000, "clothing"),
    # home and furniture
    ("futon", "布団", 15000, "home"),
    ("pillow", "枕", 4000, "home"),
    ("blanket", "毛布", 4000, "home"),
    ("bed sheets", "シーツ", 3000, "home"),
    ("mattress", "マットレス", 20000, "home"),
    ("curtains", "カーテン", 5000, "home"),
    ("desk", "デスク", 15000, "home"),
    ("chair", "椅子", 8000, "home"),
    ("office chair", "オフィスチェア", 15000, "home"),
    ("gaming chair", "ゲーミングチェア", 20000, "home"),
    ("sofa", "ソファ", 30000, "home"),
    ("bookshelf", "本棚", 8000, "home"),
    ("desk lamp", "デスクライト", 4000, "home"),
    ("storage box", "収納ボックス", 2000, "home"),
    ("hot water bottle", "湯たんぽ", 2000, "home"),
    ("detergent", "洗剤", 1000, "home"),
    ("toilet paper", "トイレットペーパー", 1500, "home"),
    ("tissues", "ティッシュ", 1200, "home"),
    ("trash bags", "ゴミ袋", 800, "home"),
    ("light bulb", "電球", 1000, "home"),
    # food and drink
    ("green tea", "緑茶", 2000, "food"),
    ("matcha", "抹茶", 3000, "food"),
    ("coffee beans", "コーヒー豆", 2500, "food"),
    ("rice", "お米", 5000, "food"),
    ("instant noodles", "インスタントラーメン", 2000, "food"),
    ("snacks", "お菓子", 2000, "food"),
    ("chocolate", "チョコレート", 2000, "food"),
    ("sake", "日本酒", 4000, "food"),
    ("beer", "ビール", 5000, "food"),
    ("wine", "ワイン", 3000, "food"),
    ("mineral water", "ミネラルウォーター", 2000, "food"),
    ("protein powder", "プロテイン", 5000, "food"),
    ("honey", "はちみつ", 3000, "food"),
    # beauty
    ("shampoo", "シャンプー", 2000, "beauty"),
    ("conditioner", "コンディショナー", 2000, "beauty"),
    ("body soap", "ボディソープ", 1500, "beauty"),
    ("face wash", "洗顔料", 1500, "beauty"),
    ("sunscreen", "日焼け止め", 2000, "beauty"),
    ("moisturizer", "保湿クリーム", 3000, "beauty"),
    ("lipstick", "口紅", 3000, "beauty"),
    ("perfume", "香水", 8000, "beauty"),
    ("face mask", "マスク", 1000, "beauty"),
    # sports and outdoor
    ("yoga mat", "ヨガマット", 3000, "sports"),
    ("dumbbells", "ダンベル", 5000, "sports"),
    ("bicycle", "自転車", 40000, "sports"),
    ("helmet", "ヘルメット", 5000, "sports"),
    ("tent", "テント", 20000, "sports"),
    ("sleeping bag", "寝袋", 6000, "sports"),
    ("fishing rod", "釣り竿", 8000, "sports"),
    ("golf balls", "ゴルフボール", 3000, "sports"),
    # baby and kids
    ("diapers", "おむつ", 3000, "baby"),
    ("baby formula", "粉ミルク", 3000, "baby"),
    ("stroller", "ベビーカー", 30000, "baby"),
    ("toys", "おもちゃ", 3000, "baby"),
    ("lego", "レゴ", 6000, "baby"),
    ("puzzle", "パズル", 2000, "baby"),
    ("board game", "ボードゲーム", 4000, "baby"),
    # pets
    ("dog food", "ドッグフード", 4000, "pet"),
    ("cat food", "キャットフード", 3000, "pet"),
    ("cat litter", "猫砂", 2000, "pet"),
    ("pet bed", "ペットベッド", 4000, "pet"),
    # stationery and gifts
    ("notebook", "ノート", 1000, "stationery"),
    ("ballpoint pen", "ボールペン", 1000, "stationery"),
    ("calendar", "カレンダー", 1500, "stationery"),
    ("gift set", "ギフトセット", 5000, "stationery"),
    ("flowers", "花", 5000, "stationery"),
]

# Extra English names that mean the same product (used by the rule parser
# and sprinkled into the training data so the model learns synonyms).
SYNONYMS = {
    "earphones": "earbuds",
    "airpods": "earbuds",
    "headset": "headphones",
    "notebook pc": "laptop",
    "notebook computer": "laptop",
    "kettle": "electric kettle",
    "fan": "electric fan",
    "hairdryer": "hair dryer",
    "toothbrush": "electric toothbrush",
    "shaver": "electric shaver",
    "portable charger": "power bank",
    "phone cover": "phone case",
    "router": "wifi router",
    "shoes": "sneakers",
    "trainers": "sneakers",
    "rucksack": "backpack",
    "luggage": "suitcase",
    "purse": "wallet",
    "watch": "wristwatch",
    "duvet": "futon",
    "lamp": "desk lamp",
    "noodles": "instant noodles",
    "ramen": "instant noodles",
    "japanese sake": "sake",
    "protein": "protein powder",
    "sunblock": "sunscreen",
    "lotion": "moisturizer",
    "fragrance": "perfume",
    "bike": "bicycle",
    "nappies": "diapers",
    "baby milk": "baby formula",
    "pram": "stroller",
    "pen": "ballpoint pen",
    "mask": "face mask",
    "tea": "green tea",
}

MODIFIERS = [
    # (english, japanese, categories it fits)
    ("wireless", "ワイヤレス", {"electronics"}),
    ("bluetooth", "Bluetooth", {"electronics"}),
    ("noise cancelling", "ノイズキャンセリング", {"electronics"}),
    ("waterproof", "防水", {"electronics", "clothing", "sports"}),
    ("lightweight", "軽量", {"electronics", "clothing", "sports", "home", "appliance", "kitchen"}),
    ("compact", "コンパクト", {"electronics", "appliance", "kitchen", "home"}),
    ("cordless", "コードレス", {"appliance"}),
    ("quiet", "静音", {"appliance", "electronics"}),
    ("rechargeable", "充電式", {"electronics", "appliance"}),
    ("foldable", "折りたたみ", {"home", "sports", "clothing"}),
    ("stainless steel", "ステンレス", {"kitchen"}),
    ("non-stick", "焦げ付かない", {"kitchen"}),
    ("large capacity", "大容量", {"kitchen", "appliance", "electronics"}),
    ("japanese-made", "日本製", {"kitchen", "home", "clothing", "beauty", "stationery"}),
    ("organic", "オーガニック", {"food", "beauty"}),
    ("gluten-free", "グルテンフリー", {"food"}),
    ("for men", "メンズ", {"clothing", "beauty"}),
    ("for women", "レディース", {"clothing", "beauty"}),
    ("for kids", "キッズ", {"clothing", "sports", "baby"}),
    ("for 1 person", "一人用", {"kitchen", "home", "appliance"}),
    ("for 2 people", "2人用", {"kitchen", "home", "sports"}),
    ("for a family", "ファミリー", {"kitchen", "home", "sports"}),
    ("gift", "ギフト", {"food", "beauty", "kitchen", "stationery"}),
    ("black", "ブラック", {"electronics", "clothing", "home", "kitchen"}),
    ("white", "ホワイト", {"electronics", "clothing", "home", "kitchen", "appliance"}),
    ("pink", "ピンク", {"clothing", "electronics"}),
    ("cotton", "綿", {"clothing", "home"}),
    ("leather", "本革", {"clothing", "home"}),
]

# Sort intents: (phrases used as adjectives, phrases used as clauses, sort value)
SORTS = [
    (["cheapest", "most affordable", "lowest priced"],
     ["sort by price low to high", "cheapest first", "lowest price first"], "+itemPrice"),
    (["most expensive", "premium", "high-end", "luxury"],
     ["sort by price high to low", "most expensive first"], "-itemPrice"),
    (["best rated", "top rated", "highest rated", "best"],
     ["sorted by rating", "best reviews first", "highest rating first"], "-reviewAverage"),
    (["most popular", "best selling", "most reviewed", "popular"],
     ["most popular first", "sort by number of reviews", "show the popular ones first"], "-reviewCount"),
    (["newest", "latest", "brand new"],
     ["newest first", "sort by newest"], "-updateTimestamp"),
]

PRODUCT_BY_EN = {p[0]: p for p in PRODUCTS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_target(product_en, mods, min_price, max_price, sort):
    """Build the JSON target for one request."""
    prod = PRODUCT_BY_EN[product_en]
    mod_map = {m[0]: m[1] for m in MODIFIERS}
    ja_terms = [mod_map[m] for m in mods] + [prod[1]]
    en_terms = list(mods) + [prod[0]]
    return {
        "keyword_ja": " ".join(ja_terms),
        "keyword_en": " ".join(en_terms),
        "min_price": min_price,
        "max_price": max_price,
        "sort": sort,
    }


def to_json(obj):
    return json.dumps(obj, ensure_ascii=False)


def _round_price(x):
    if x < 1000:
        return int(round(x / 100.0)) * 100 or 100
    if x < 10000:
        return int(round(x / 500.0)) * 500
    return int(round(x / 1000.0)) * 1000


def _fmt_price(x, rng):
    style = rng.random()
    if x >= 1000 and x % 1000 == 0 and style < 0.12:
        return f"{x // 1000}k yen"
    if x >= 1000 and x % 1000 == 0 and style < 0.2:
        return f"¥{x // 1000}k"
    if style < 0.45:
        return f"¥{x:,}"
    if style < 0.65:
        return f"{x:,} yen"
    if style < 0.85:
        return f"{x} yen"
    return f"{x}円"


# ---------------------------------------------------------------------------
# Synthetic data generator
# ---------------------------------------------------------------------------
PRODUCT_TEMPLATES = [
    "{s} {p} {b}",
    "i need a {p} {b}",
    "I need {s} {p} {b}",
    "looking for a {p} {b}, {sc}",
    "Looking for {s} {p}",
    "can you find me a {p}? {b}",
    "show me {s} {p}",
    "show me {p} {b}",
    "{p} {b}",
    "{p}",
    "{s} {p}",
    "what's the {s} {p} on rakuten {b}",
    "present idea: {p} {b}",
    "recommend a {p} {b} please",
    "my mom wants a {p}, {b}",
    "need {p} asap {b}",
    "any good {p} {b}?",
    "i want to buy {p} {b}. {sc}",
    "{p} {b} {sc}",
    "find {s} {p} for me {b}",
    "pls suggest {p} {b}",
    "Which {p} should I buy {b}?",
    "buying a {p} for my new apartment {b}",
    "{s} {p} please",
]

BUDGET_MAX = ["under {x}", "below {x}", "less than {x}", "within {x}", "max {x}",
              "budget {x}", "no more than {x}", "up to {x}", "my budget is {x}"]
BUDGET_MIN = ["over {x}", "above {x}", "at least {x}", "more than {x}"]
BUDGET_RANGE = ["between {x} and {y}", "{x} to {y}", "from {x} to {y}", "{x}-{y}"]
BUDGET_AROUND = ["around {x}", "about {x}", "roughly {x}"]


def _sample_one(rng):
    prod = rng.choice(PRODUCTS)
    en, ja, typical, cat = prod

    # modifiers that fit this category (0, 1 or 2 of them)
    fitting = [m for m in MODIFIERS if cat in m[2] and m[0] not in en]
    n_mods = rng.choices([0, 1, 2], weights=[50, 38, 12])[0]
    mods = rng.sample(fitting, k=min(n_mods, len(fitting))) if fitting else []
    mod_names = [m[0] for m in mods]

    # product phrase shown to the user (maybe with a synonym)
    shown = en
    syns = [s for s, target in SYNONYMS.items() if target == en]
    if syns and rng.random() < 0.3:
        shown = rng.choice(syns)
    phrase = " ".join(mod_names + [shown])

    # budget
    min_price, max_price, budget_text = None, None, ""
    r = rng.random()
    if r < 0.38:
        x = _round_price(typical * rng.uniform(0.5, 2.0))
        max_price = x
        budget_text = rng.choice(BUDGET_MAX).format(x=_fmt_price(x, rng))
    elif r < 0.48:
        x = _round_price(typical * rng.uniform(0.3, 0.9))
        y = _round_price(typical * rng.uniform(1.1, 2.5))
        if y <= x:
            y = x + 1000
        min_price, max_price = x, y
        budget_text = rng.choice(BUDGET_RANGE).format(x=_fmt_price(x, rng), y=_fmt_price(y, rng))
    elif r < 0.56:
        x = _round_price(typical * rng.uniform(0.6, 1.5))
        min_price, max_price = _round_price(x * 0.8), _round_price(x * 1.2)
        budget_text = rng.choice(BUDGET_AROUND).format(x=_fmt_price(x, rng))
    elif r < 0.63:
        x = _round_price(typical * rng.uniform(0.8, 2.0))
        min_price = x
        budget_text = rng.choice(BUDGET_MIN).format(x=_fmt_price(x, rng))

    # sort
    sort = "standard"
    s_adj, s_clause = "", ""
    if rng.random() < 0.55:
        adjs, clauses, sort = rng.choice(SORTS)
        s_adj = rng.choice(adjs)
        s_clause = rng.choice(clauses)

    # pick a template that fits what we have
    candidates = []
    for t in PRODUCT_TEMPLATES:
        needs_b = "{b}" in t
        needs_s = "{s}" in t
        needs_sc = "{sc}" in t
        has_b = bool(budget_text)
        has_s = sort != "standard"
        if needs_b != has_b:
            continue
        if has_s and not (needs_s or needs_sc):
            continue
        if (needs_s or needs_sc) and not has_s:
            continue
        candidates.append(t)
    if not candidates:
        # fall back to a simple combination
        parts = [s_adj, phrase, budget_text]
        text = " ".join(p for p in parts if p)
    else:
        t = rng.choice(candidates)
        text = t.format(s=s_adj, p=phrase, b=budget_text, sc=s_clause)

    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace(" ,", ",").replace(" ?", "?").replace(" .", ".")
    if rng.random() < 0.3:
        text = text.lower()
    elif rng.random() < 0.2:
        text = text[0].upper() + text[1:]

    target = make_target(en, mod_names, min_price, max_price, sort)
    return {"request": text, "target": target}


# ---------------------------------------------------------------------------
# Natural, messy phrasings. The rule parser mostly fails on these; this is
# where our own fine-tuned model is supposed to beat the rules.
# ---------------------------------------------------------------------------
NATURAL_MAX = ["nothing over {x}", "can spend maybe {x}", "can't spend more than {x}",
               "keep it under {x}", "{x} max", "{x} or less", "my limit is {x}",
               "won't pay more than {x}", "shouldn't cost more than {x}", "not more than {x}"]
NATURAL_MIN = ["{x} or more", "not cheaper than {x}", "starting from {x}", "minimum {x}"]

NATURAL_SORTS = [
    (["cheap", "affordable", "inexpensive"],
     ["that won't break the bank", "as cheap as possible", "the cheaper the better"], "+itemPrice"),
    (["fancy", "top of the line", "really nice"],
     ["money is no issue", "price doesn't matter, show the expensive ones"], "-itemPrice"),
    (["good quality", "well reviewed", "reliable", "highly rated"],
     ["that people really love", "with great reviews", "that won't break easily"], "-reviewAverage"),
    (["trending", "bestseller", "everyone's favourite"],
     ["that most people buy", "that everyone is buying", "what's selling the most"], "-reviewCount"),
    (["just released", "this year's", "brand-new model"],
     ["just released this month", "from the new arrivals"], "-updateTimestamp"),
]

# (how a person might describe it, product, modifiers implied by the description)
DESCRIPTIONS = [
    ("something to keep my coffee hot", "tumbler", []),
    ("a machine to cook rice", "rice cooker", []),
    ("something to boil water fast", "electric kettle", []),
    ("a bag to carry my laptop to college", "backpack", []),
    ("something for my cat to sleep on", "pet bed", []),
    ("something to listen to music on the train", "earbuds", []),
    ("earphones without wires", "earbuds", ["wireless"]),
    ("headphones that block noise", "headphones", ["noise cancelling"]),
    ("a robot that cleans the floor by itself", "robot vacuum", []),
    ("something to charge my phone on the go", "power bank", []),
    ("something to keep my room warm", "heater", []),
    ("something to dry my hair", "hair dryer", []),
    ("shoes for jogging", "running shoes", []),
    ("a comfy chair for long hours of work", "office chair", []),
    ("food for my puppy", "dog food", []),
    ("something to protect my phone", "phone case", []),
    ("a table to work from home", "desk", []),
    ("a warm jacket for the japanese winter", "down jacket", []),
    ("clean air in my bedroom", "air purifier", []),
    ("something for my baby to ride in", "stroller", []),
    ("a summer kimono for the festival", "yukata", []),
    ("a heated table", "kotatsu", []),
    ("stuff to make my skin less dry", "moisturizer", []),
    ("something to carry water to the gym", "water bottle", []),
    ("a speaker for my phone without cables", "speaker", ["bluetooth"]),
    ("a mat to do yoga at home", "yoga mat", []),
    ("a big bag for my trip", "suitcase", ["large capacity"]),
    ("a present for my mom", "gift set", []),
    ("japanese snacks to send home", "snacks", []),
    ("matcha powder", "matcha", []),
    ("a quiet fan for summer nights", "electric fan", ["quiet"]),
    ("a small rice cooker for living alone", "rice cooker", ["for 1 person"]),
    ("a pan that food doesn't stick to", "frying pan", ["non-stick"]),
    ("a vacuum without a cord", "vacuum cleaner", ["cordless"]),
    ("a watch that tracks my steps", "smartwatch", []),
    ("a coat for women", "coat", ["for women"]),
    ("sneakers for my son", "sneakers", ["for kids"]),
    ("a waterproof watch for swimming", "smartwatch", ["waterproof"]),
]

NATURAL_TEMPLATES = [
    "{d}, {b}",
    "I'm looking for {d}. {b}",
    "hey can you help me find {d}? {b}",
    "{sa} {d} {b}",
    "{d} {sc}",
    "{d} {sc}, {b}",
    "i just moved to tokyo and need {d}",
    "i just moved to japan and need {d} {sc}",
    "what should i get? {d}, {b}",
    "{d}",
]

# Telugu-English and Hindi-English, because real users mix languages.
MIXED_TEMPLATES = [
    ("naku {x} lopu {p} kavali", "max", None),
    ("{x} lopu manchi {p} chupinchu", "max", "-reviewAverage"),
    ("cheap ga unna {p} kavali", None, "+itemPrice"),
    ("best {p} edi? {x} lopu", "max", "-reviewAverage"),
    ("andaru konee {p} chupinchu", None, "-reviewCount"),
    ("mujhe {x} ke andar {p} chahiye", "max", None),
    ("sabse sasta {p} dikhao", None, "+itemPrice"),
    ("sabse popular {p} dikhao", None, "-reviewCount"),
    ("best {p} batao {x} tak", "max", "-reviewAverage"),
    ("{x} se upar wala {p} dikhao", "min", None),
]


def _fmt_price_natural(x, rng):
    style = rng.random()
    if x >= 1000 and x % 1000 == 0 and style < 0.3:
        return f"{x // 1000} thousand yen"
    if x >= 10000 and x % 1000 == 0 and style < 0.45:
        return f"{x / 10000:g}万円"
    if x >= 1000 and x % 1000 == 0 and style < 0.6:
        return f"{x // 1000}k"
    if style < 0.8:
        return f"{x} yen"
    return f"¥{x:,}"


def _sample_natural(rng):
    kind = rng.random()
    min_price, max_price, sort = None, None, "standard"

    if kind < 0.25:
        # code-mixed Telugu/Hindi + English
        prod = rng.choice(PRODUCTS)
        en, ja, typical, cat = prod
        template, budget_kind, sort_val = rng.choice(MIXED_TEMPLATES)
        x = _round_price(typical * rng.uniform(0.6, 2.0))
        if budget_kind == "max":
            max_price = x
        elif budget_kind == "min":
            min_price = x
        sort = sort_val or "standard"
        text = template.format(x=_fmt_price_natural(x, rng), p=en)
        return {"request": text, "target": make_target(en, [], min_price, max_price, sort)}

    desc, en, mods = rng.choice(DESCRIPTIONS)
    typical = PRODUCT_BY_EN[en][2]

    budget_text = ""
    r = rng.random()
    if r < 0.45:
        x = _round_price(typical * rng.uniform(0.5, 2.0))
        max_price = x
        budget_text = rng.choice(NATURAL_MAX).format(x=_fmt_price_natural(x, rng))
    elif r < 0.55:
        x = _round_price(typical * rng.uniform(0.8, 2.0))
        min_price = x
        budget_text = rng.choice(NATURAL_MIN).format(x=_fmt_price_natural(x, rng))

    sa, sc = "", ""
    if rng.random() < 0.5:
        adjs, clauses, sort = rng.choice(NATURAL_SORTS)
        sa, sc = rng.choice(adjs), rng.choice(clauses)

    candidates = []
    for t in NATURAL_TEMPLATES:
        nb, ns = "{b}" in t, ("{sa}" in t or "{sc}" in t)
        if nb != bool(budget_text):
            continue
        if ns != (sort != "standard"):
            continue
        candidates.append(t)
    if candidates:
        text = rng.choice(candidates).format(d=desc, b=budget_text, sa=sa, sc=sc)
    else:
        text = " ".join(p for p in [sa, desc, budget_text] if p)
    text = re.sub(r"\s+", " ", text).strip()
    return {"request": text, "target": make_target(en, mods, min_price, max_price, sort)}


def generate_examples(n=4000, seed=42, natural_share=0.4):
    """Generate n unique (request, target) pairs: templated + natural/mixed."""
    rng = random.Random(seed)
    seen, out = set(), []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        ex = _sample_natural(rng) if rng.random() < natural_share else _sample_one(rng)
        if ex["request"] in seen:
            continue
        seen.add(ex["request"])
        out.append(ex)
    return out


# ---------------------------------------------------------------------------
# Rule-based parser (fallback when our model is not loaded)
# ---------------------------------------------------------------------------
_AMT = r"(?:¥|￥)?\s?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(k|K|千|万)?\s?(?:yen|円|jpy|JPY)?"


def _amount(num, unit):
    v = float(num.replace(",", ""))
    if unit in ("k", "K", "千"):
        v *= 1000
    elif unit == "万":
        v *= 10000
    return int(v)


def _find_budget(text):
    t = text.lower()
    m = re.search(r"(?:between|from)\s+" + _AMT + r"\s+(?:and|to)\s+" + _AMT, t)
    if not m:
        m = re.search(_AMT + r"\s?(?:-|to)\s?" + _AMT, t)
        if m and not re.search(r"(?:¥|￥|yen|円|k\b)", m.group(0)):
            m = None
    if m:
        lo, hi = _amount(m.group(1), m.group(2)), _amount(m.group(3), m.group(4))
        if hi > lo:
            return lo, hi
    m = re.search(r"(?:around|about|roughly)\s+" + _AMT, t)
    if m:
        x = _amount(m.group(1), m.group(2))
        return _round_price(x * 0.8), _round_price(x * 1.2)
    m = re.search(r"(?:over|above|at least|(?<!no )more than)\s+" + _AMT, t)
    if m:
        return _amount(m.group(1), m.group(2)), None
    m = re.search(r"(?:under|below|less than|within|max|budget(?: is)?|no more than|up to)\s+" + _AMT, t)
    if m:
        return None, _amount(m.group(1), m.group(2))
    return None, None


def _find_sort(text):
    t = " " + text.lower() + " "
    # longest phrases first so "best selling" beats "best"
    pairs = []
    for adjs, clauses, value in SORTS:
        for ph in adjs + clauses:
            pairs.append((ph, value))
    pairs.sort(key=lambda p: -len(p[0]))
    for ph, value in pairs:
        if re.search(r"(?<![a-z])" + re.escape(ph) + r"(?![a-z])", t):
            return value
    return "standard"


def _find_product(text):
    t = " " + text.lower() + " "
    names = [(p[0], p[0]) for p in PRODUCTS] + list(SYNONYMS.items())
    names.sort(key=lambda p: -len(p[0]))
    for name, canonical in names:
        if re.search(r"(?<![a-z])" + re.escape(name) + r"s?(?![a-z])", t):
            return canonical
    return None


def _find_modifiers(text, product_en):
    t = " " + text.lower() + " "
    cat = PRODUCT_BY_EN[product_en][3] if product_en else None
    found = []
    for en, ja, cats in MODIFIERS:
        if cat and cat not in cats:
            continue
        if en in product_en:
            continue
        if re.search(r"(?<![a-z])" + re.escape(en) + r"(?![a-z])", t):
            found.append(en)
    # keep the order they appear in the modifier list (same as training data
    # only when the user wrote them in that order, so sort by position in text)
    found.sort(key=lambda m: t.find(m))
    return found


def rule_parse(text):
    """Return search params dict, or None if no known product was found."""
    product = _find_product(text)
    if not product:
        return None
    mods = _find_modifiers(text, product)
    lo, hi = _find_budget(text)
    sort = _find_sort(text)
    return make_target(product, mods, lo, hi, sort)


# ---------------------------------------------------------------------------
# Validation of a model's JSON output
# ---------------------------------------------------------------------------
def parse_model_output(raw):
    """Extract and validate the JSON object a model produced. Returns dict or None."""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or not str(obj.get("keyword_ja", "")).strip():
        return None
    out = {
        "keyword_ja": str(obj.get("keyword_ja")).strip(),
        "keyword_en": str(obj.get("keyword_en", "")).strip(),
        "min_price": None,
        "max_price": None,
        "sort": obj.get("sort") if obj.get("sort") in VALID_SORTS else "standard",
    }
    for key in ("min_price", "max_price"):
        v = obj.get(key)
        if isinstance(v, (int, float)) and 0 < v < 999_999_999:
            out[key] = int(v)
    if out["min_price"] and out["max_price"] and out["max_price"] <= out["min_price"]:
        out["max_price"] = None
    return out


if __name__ == "__main__":
    for ex in generate_examples(8, seed=1):
        print(ex["request"], "->", to_json(ex["target"]))
