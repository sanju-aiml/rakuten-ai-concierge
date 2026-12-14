"""Brands and companies Kaimono AI recognises in requests (any language, after translation), barcodes and photos.

Each line: English name | Japanese name | website | categories | other spellings | only with these products
"only with these products" is for names that are also ordinary words (apple, brother, sharp, puma...): those count as a
brand only when the request also names one of these products.
Logos shown on the website are the companies' own site icons, used only to label which brand was found.
"""
import re

_TABLE = """
Sony | ソニー | sony.com | electronics appliance | | |
Panasonic | パナソニック | panasonic.com | electronics appliance kitchen beauty | | |
Apple | アップル | apple.com | electronics | iphone, ipad, macbook, airpods | laptop, tablet, smartwatch, earbuds, headphones, charger, phone case, usb cable, mouse, keyboard
Samsung | サムスン | samsung.com | electronics | galaxy | |
Anker | アンカー | anker.com | electronics | | |
Bose | ボーズ | bose.com | electronics | | |
Audio-Technica | オーディオテクニカ | audio-technica.com | electronics | audio technica, audiotechnica | |
JBL | JBL | jbl.com | electronics | | |
Logicool | ロジクール | logicool.co.jp | electronics | logitech | |
Sharp | シャープ | sharp.co.jp | electronics appliance | | microwave, air purifier, humidifier, dehumidifier, heater, monitor, electric fan
Canon | キヤノン | canon.com | electronics | | camera, printer, tripod
Nikon | ニコン | nikon.com | electronics | | |
Fujifilm | 富士フイルム | fujifilm.com | electronics | fuji film | |
Epson | エプソン | epson.jp | electronics | | |
Brother | ブラザー | brother.co.jp | electronics | | printer
Lenovo | レノボ | lenovo.com | electronics | | |
ASUS | エイスース | asus.com | electronics | | |
Dell | デル | dell.com | electronics | | laptop, monitor, mouse, keyboard
HP | HP | hp.com | electronics | | laptop, printer, monitor, mouse, keyboard
Microsoft | マイクロソフト | microsoft.com | electronics | xbox, surface | |
Nintendo | 任天堂 | nintendo.com | electronics baby | nintendo switch | |
Xiaomi | シャオミ | mi.com | electronics appliance | | |
Google | グーグル | google.com | electronics | pixel | smartwatch, earbuds, speaker, wifi router, tablet, laptop, phone case, charger
Buffalo | バッファロー | buffalo.jp | electronics | | wifi router, external hard drive, usb flash drive, sd card
Elecom | エレコム | elecom.co.jp | electronics | | |
SanDisk | サンディスク | sandisk.com | electronics | | |
Garmin | ガーミン | garmin.com | electronics sports | | |
Casio | カシオ | casio.com | electronics clothing | g-shock, gshock | |
Seiko | セイコー | seiko.co.jp | clothing | | |
Citizen | シチズン | citizen.jp | clothing | | wristwatch
Razer | レイザー | razer.com | electronics | | |
TP-Link | ティーピーリンク | tp-link.com | electronics | tplink, tp link | |
Dyson | ダイソン | dyson.com | appliance | | |
Hitachi | 日立 | hitachi.co.jp | appliance kitchen | | |
Toshiba | 東芝 | toshiba.co.jp | appliance kitchen electronics | | |
Mitsubishi Electric | 三菱電機 | mitsubishielectric.co.jp | appliance kitchen | mitsubishi | |
Daikin | ダイキン | daikin.com | appliance | | |
Zojirushi | 象印 | zojirushi.co.jp | kitchen | | |
Tiger | タイガー | tiger-corporation.com | kitchen | tiger corporation | rice cooker, electric kettle, water bottle, tumbler, lunch box, toaster
T-fal | ティファール | t-fal.co.jp | kitchen | tefal, t fal | |
Iris Ohyama | アイリスオーヤマ | irisohyama.co.jp | appliance kitchen home | irisohyama | |
Balmuda | バルミューダ | balmuda.com | appliance kitchen | | |
De'Longhi | デロンギ | delonghi.com | kitchen appliance | delonghi, de longhi | |
Philips | フィリップス | philips.com | appliance kitchen beauty | sonicare | |
Braun | ブラウン | braun.com | appliance beauty | | |
iRobot | アイロボット | irobot.com | appliance | roomba | |
Makita | マキタ | makita.co.jp | appliance | | |
Thermos | サーモス | thermos.com | kitchen | | water bottle, tumbler, lunch box, pot, mug
Nespresso | ネスプレッソ | nespresso.com | kitchen food | | |
Le Creuset | ル・クルーゼ | lecreuset.com | kitchen | lecreuset | |
Twinbird | ツインバード | twinbird.jp | appliance kitchen | | |
Nike | ナイキ | nike.com | clothing sports | | |
Adidas | アディダス | adidas.com | clothing sports | | |
Uniqlo | ユニクロ | uniqlo.com | clothing | | |
GU | ジーユー | gu-global.com | clothing | | |
Asics | アシックス | asics.com | clothing sports | | |
Puma | プーマ | puma.com | clothing sports | | sneakers, running shoes, t-shirt, hoodie, socks, backpack, hat
New Balance | ニューバランス | newbalance.com | clothing sports | newbalance | |
The North Face | ザ・ノース・フェイス | thenorthface.com | clothing sports | north face, northface | |
Patagonia | パタゴニア | patagonia.com | clothing sports | | down jacket, coat, hoodie, backpack, t-shirt, hat, fleece
Columbia | コロンビア | columbia.com | clothing sports | | down jacket, coat, rain boots, hat, backpack, hoodie, gloves
Mizuno | ミズノ | mizuno.jp | clothing sports | | |
Converse | コンバース | converse.com | clothing | | sneakers
Vans | バンズ | vans.com | clothing | | sneakers, backpack, socks, hat
Levi's | リーバイス | levi.com | clothing | levis, levi | |
Ray-Ban | レイバン | ray-ban.com | clothing | rayban, ray ban | |
Samsonite | サムソナイト | samsonite.com | clothing | | |
Coach | コーチ | coach.com | clothing | | wallet, backpack, wristwatch, perfume
Gucci | グッチ | gucci.com | clothing beauty | | |
Louis Vuitton | ルイ・ヴィトン | louisvuitton.com | clothing | louis vuitton | |
Muji | 無印良品 | muji.com | home clothing kitchen stationery beauty | mujirushi | |
Nitori | ニトリ | nitori.co.jp | home kitchen | | |
IKEA | イケア | ikea.com | home kitchen | | |
Francfranc | フランフラン | francfranc.com | home kitchen | | |
Okamura | オカムラ | okamura.co.jp | home | | |
Herman Miller | ハーマンミラー | hermanmiller.com | home | | |
Tempur | テンピュール | tempur.com | home | | |
Nishikawa | 西川 | nishikawa1566.com | home | | |
Airweave | エアウィーヴ | airweave.jp | home | | |
Coleman | コールマン | coleman.com | sports | | |
Snow Peak | スノーピーク | snowpeak.com | sports kitchen | snowpeak | |
Montbell | モンベル | montbell.jp | sports clothing | mont-bell | |
Yonex | ヨネックス | yonex.com | sports | | |
Shimano | シマノ | shimano.com | sports | | |
Daiwa | ダイワ | daiwa.com | sports | | |
Callaway | キャロウェイ | callawaygolf.com | sports | | |
Titleist | タイトリスト | titleist.com | sports | | |
Glico | グリコ | glico.com | food | ezaki glico | |
Pocky | ポッキー | glico.com | food | | |
Meiji | 明治 | meiji.co.jp | food | | |
Morinaga | 森永 | morinaga.co.jp | food | | |
Lotte | ロッテ | lotte.co.jp | food | | |
Calbee | カルビー | calbee.co.jp | food | | |
Nissin | 日清 | nissin.com | food | cup noodle | |
Kikkoman | キッコーマン | kikkoman.com | food | | |
Ito En | 伊藤園 | itoen.co.jp | food | itoen | |
Suntory | サントリー | suntory.com | food | | |
Asahi | アサヒ | asahibeer.co.jp | food | | |
Kirin | キリン | kirin.co.jp | food | | |
Sapporo | サッポロ | sapporobeer.jp | food | | beer
Nestle | ネスレ | nestle.com | food | nescafe, kitkat, kit kat | |
UCC | UCC | ucc.co.jp | food | | |
Starbucks | スターバックス | starbucks.com | food | | |
Coca-Cola | コカ・コーラ | coca-cola.com | food | coca cola, cocacola | |
Ajinomoto | 味の素 | ajinomoto.com | food | | |
Myprotein | マイプロテイン | myprotein.com | food | my protein | |
Dassai | 獺祭 | asahishuzo.ne.jp | food | | |
Shiseido | 資生堂 | shiseido.co.jp | beauty | | |
Kao | 花王 | kao.com | beauty home | biore | |
Kose | コーセー | kose.co.jp | beauty | | |
SK-II | SK-II | sk-ii.com | beauty | sk2, sk ii | |
Nivea | ニベア | nivea.com | beauty | | |
Dove | ダヴ | dove.com | beauty | | body soap, shampoo, conditioner, face wash, moisturizer
Lux | ラックス | lux.com | beauty | | shampoo, conditioner, body soap
L'Oreal | ロレアル | loreal.com | beauty | loreal | |
Chanel | シャネル | chanel.com | beauty clothing | | |
Dior | ディオール | dior.com | beauty clothing | | |
Pantene | パンテーン | pantene.com | beauty | | |
Oral-B | オーラルB | oralb.com | appliance beauty | oral b, oralb | |
Lion | ライオン | lion.co.jp | home beauty | | detergent, shampoo, body soap, face wash
Pampers | パンパース | pampers.com | baby | | |
Merries | メリーズ | merries.jp | baby | | |
Moony | ムーニー | unicharm.co.jp | baby | | |
Unicharm | ユニ・チャーム | unicharm.co.jp | baby pet home | | |
Pigeon | ピジョン | pigeon.co.jp | baby | | baby formula, diapers, stroller, toys
Combi | コンビ | combi.co.jp | baby | | |
Aprica | アップリカ | aprica.jp | baby | | |
Bandai | バンダイ | bandai.co.jp | baby | | |
Takara Tomy | タカラトミー | takaratomy.co.jp | baby | tomy, takaratomy | |
Sanrio | サンリオ | sanrio.co.jp | baby stationery | hello kitty | |
Pokemon | ポケモン | pokemon.com | baby | pokémon | |
Royal Canin | ロイヤルカナン | royalcanin.com | pet | | |
Hill's | ヒルズ | hillspet.com | pet | hills | dog food, cat food
Purina | ピュリナ | purina.com | pet | | |
Ciao | チャオ | inaba-petfood.co.jp | pet | inaba | cat food
Pilot | パイロット | pilot.co.jp | stationery | | ballpoint pen, notebook
Zebra | ゼブラ | zebra.co.jp | stationery | | ballpoint pen
Pentel | ぺんてる | pentel.co.jp | stationery | | |
Uni | 三菱鉛筆 | mpuni.co.jp | stationery | uni-ball, uniball, mitsubishi pencil | |
Kokuyo | コクヨ | kokuyo.co.jp | stationery | | |
Moleskine | モレスキン | moleskine.com | stationery | | |
Tombow | トンボ | tombow.com | stationery | | |
Lamy | ラミー | lamy.com | stationery | | |
Scottie | スコッティ | crecia.jp | home | | |
Elleair | エリエール | daio-paper.co.jp | home | | |
"""

BRANDS = []
for _line in _TABLE.strip().splitlines():
    _en, _ja, _domain, _cats, _aliases, _only = [c.strip() for c in _line.split("|")][:6]
    BRANDS.append({
        "en": _en, "ja": _ja, "domain": _domain, "categories": set(_cats.split()),
        "aliases": [a.strip().lower() for a in _aliases.split(",") if a.strip()],
        "only_with": [p.strip().lower() for p in _only.split(",") if p.strip()],
    })
BRAND_BY_EN = {b["en"]: b for b in BRANDS}



# What each company is known for (used for training examples and for "more from this brand" suggestions).
_LINES = """
Sony: headphones, earbuds, speaker, camera, game controller, sd card, batteries
Panasonic: rice cooker, microwave, hair dryer, electric shaver, electric toothbrush, vacuum cleaner, batteries, massager, toaster
Samsung: tablet, smartwatch, earbuds, monitor, sd card, external hard drive, charger
Anker: power bank, charger, usb cable, speaker, earbuds
Bose: headphones, earbuds, speaker
Audio-Technica: headphones, earbuds
JBL: speaker, headphones, earbuds
Logicool: mouse, gaming mouse, keyboard, webcam, game controller
Canon: camera, printer, tripod
Nikon: camera, tripod
Fujifilm: camera
Epson: printer
Brother: printer
Lenovo: laptop, tablet, monitor
ASUS: laptop, monitor, wifi router
Dell: laptop, monitor, keyboard, mouse
HP: laptop, printer, monitor
Microsoft: laptop, keyboard, mouse, game controller
Nintendo: game controller, toys
Xiaomi: smartwatch, power bank, earbuds, robot vacuum, tablet
Google: smartwatch, earbuds, speaker, wifi router
Buffalo: wifi router, external hard drive, usb flash drive
TP-Link: wifi router
Elecom: mouse, keyboard, usb cable, charger, phone case, extension cord
SanDisk: sd card, usb flash drive, external hard drive
Garmin: smartwatch
Casio: wristwatch, smartwatch
Seiko: wristwatch
Citizen: wristwatch
Razer: gaming mouse, keyboard, headphones, gaming chair
Dyson: vacuum cleaner, hair dryer, air purifier, electric fan, heater
Hitachi: rice cooker, microwave, vacuum cleaner, toaster
Toshiba: rice cooker, microwave, vacuum cleaner
Mitsubishi Electric: rice cooker, microwave, vacuum cleaner
Daikin: air purifier, humidifier, dehumidifier
Zojirushi: rice cooker, electric kettle, water bottle, tumbler, lunch box
Tiger: rice cooker, electric kettle, water bottle, tumbler, lunch box
T-fal: frying pan, pot, electric kettle
Iris Ohyama: vacuum cleaner, air purifier, rice cooker, electric fan, storage box, desk lamp, dehumidifier
Balmuda: toaster, electric fan, electric kettle
De'Longhi: coffee maker, heater, electric kettle, toaster
Philips: electric toothbrush, electric shaver, air fryer, hair dryer
Braun: electric shaver, electric toothbrush
iRobot: robot vacuum
Makita: vacuum cleaner
Thermos: water bottle, tumbler, lunch box, mug
Nespresso: coffee maker, coffee beans
Le Creuset: pot, frying pan, mug
Twinbird: kotatsu, toaster, electric fan
Nike: sneakers, running shoes, t-shirt, hoodie, socks, backpack, hat
Adidas: sneakers, running shoes, t-shirt, hoodie, socks, backpack
Asics: running shoes, sneakers, socks
Puma: sneakers, running shoes, t-shirt, hoodie
New Balance: sneakers, running shoes
Mizuno: running shoes, golf balls
Uniqlo: t-shirt, hoodie, jeans, socks, pajamas, down jacket, coat, gloves, scarf
GU: t-shirt, hoodie, jeans, pajamas, coat
The North Face: down jacket, coat, backpack, hoodie, hat, gloves
Patagonia: down jacket, coat, backpack, hoodie
Columbia: down jacket, coat, rain boots, hat, backpack
Montbell: down jacket, backpack, sleeping bag, tent, rain boots
Converse: sneakers
Vans: sneakers
Levi's: jeans
Ray-Ban: sunglasses
Samsonite: suitcase, backpack
Coach: wallet, backpack
Gucci: wallet, perfume, sunglasses
Louis Vuitton: wallet
Chanel: perfume, lipstick
Dior: perfume, lipstick
Muji: storage box, notebook, ballpoint pen, pillow, bed sheets, t-shirt, face wash, moisturizer
Nitori: sofa, desk, chair, bookshelf, curtains, storage box, pillow, mattress
IKEA: sofa, desk, chair, bookshelf, storage box, desk lamp
Francfranc: mug, curtains, storage box, desk lamp
Okamura: office chair, desk
Herman Miller: office chair
Tempur: pillow, mattress
Nishikawa: pillow, futon, blanket, mattress
Airweave: mattress, pillow
Coleman: tent, sleeping bag
Snow Peak: tent, sleeping bag
Yonex: golf balls
Shimano: bicycle, fishing rod
Daiwa: fishing rod
Callaway: golf balls
Titleist: golf balls
Glico: chocolate, snacks
Pocky: chocolate, snacks
Meiji: chocolate, snacks
Morinaga: chocolate, snacks
Lotte: chocolate, snacks
Calbee: snacks
Nissin: instant noodles
Ito En: green tea, matcha
Suntory: beer, mineral water
Asahi: beer
Kirin: beer
Sapporo: beer
Nestle: coffee beans, chocolate
UCC: coffee beans
Starbucks: coffee beans
Myprotein: protein powder
Dassai: sake
Shiseido: moisturizer, sunscreen, face wash, lipstick
Kao: shampoo, body soap, face wash, detergent
Kose: moisturizer, sunscreen, face wash
SK-II: moisturizer, face mask
Nivea: moisturizer, sunscreen, body soap
Dove: body soap, shampoo, conditioner
Lux: shampoo, conditioner, body soap
L'Oreal: shampoo, moisturizer, lipstick
Pantene: shampoo, conditioner
Oral-B: electric toothbrush
Lion: detergent
Pampers: diapers
Merries: diapers
Moony: diapers
Unicharm: diapers, cat litter
Pigeon: baby formula
Combi: stroller
Aprica: stroller
Bandai: toys
Takara Tomy: toys, puzzle
Sanrio: toys, notebook, mug
Pokemon: toys, board game
Royal Canin: dog food, cat food
Hill's: dog food, cat food
Purina: dog food, cat food
Ciao: cat food
Pilot: ballpoint pen
Zebra: ballpoint pen
Pentel: ballpoint pen
Uni: ballpoint pen
Tombow: ballpoint pen
Lamy: ballpoint pen
Kokuyo: notebook
Moleskine: notebook
Scottie: tissues, toilet paper
Elleair: tissues, toilet paper
"""
for _l in _LINES.strip().splitlines():
    _name, _prods = _l.split(":", 1)
    BRAND_BY_EN[_name.strip()]["products"] = [p.strip() for p in _prods.split(",") if p.strip()]
for _b in BRANDS:
    _b.setdefault("products", list(_b["only_with"]))   # brands without a line: brand-only searches


def logo_url(domain):
    """The brand's own site icon, used only to label which brand was found."""
    return f"https://www.google.com/s2/favicons?domain={domain}&sz=64"


def public(b):
    return {"en": b["en"], "ja": b["ja"], "domain": b["domain"], "logo": logo_url(b["domain"])} if b else None


def _has_word(text, word):
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text) is not None


def find_brand(*texts):
    """First brand mentioned in any of the texts (English, Japanese or both). Returns the brand dict or None."""
    for text in texts:
        if not text:
            continue
        low = text.lower().replace("’", "'")
        best = None
        for b in BRANDS:
            pos, by_alias = -1, False
            if b["ja"] and b["ja"] in text and not b["ja"].isascii():
                pos, by_alias = text.find(b["ja"]), True
            else:
                for name in b["aliases"] + [b["en"].lower()]:      # distinctive spellings first
                    if _has_word(low, name):
                        pos, by_alias = low.find(name), name != b["en"].lower() or not b["only_with"]
                        break
            if pos < 0:
                continue
            if b["only_with"] and not by_alias and not any(_has_word(low, p) or _has_word(low, p + "s") for p in b["only_with"]):
                continue
            if best is None or pos < best[0]:
                best = (pos, b)
        if best:
            return best[1]
    return None


def add_brand(params, brand):
    """Put the brand in front of the search keywords (once)."""
    if not params or not brand:
        return params
    p = dict(params)
    if brand["ja"] not in p["keyword_ja"]:
        p["keyword_ja"] = f"{brand['ja']} {p['keyword_ja']}".strip()
    if brand["en"].lower() not in p.get("keyword_en", "").lower():
        p["keyword_en"] = f"{brand['en']} {p.get('keyword_en', '')}".strip()
    return p
