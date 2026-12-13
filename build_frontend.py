"""Builds frontend/index.html from the template + the product vocabulary in backend/shopping_parser.py."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))
import shopping_parser as sp

vocab = {
    "products": [[p[0], p[1], p[3]] for p in sp.PRODUCTS],
    "synonyms": sp.SYNONYMS,
    "modifiers": [[m[0], m[1], sorted(m[2])] for m in sp.MODIFIERS],
    "sorts": [[adjs + clauses, value] for adjs, clauses, value in sp.SORTS],
}
tpl = open(os.path.join(HERE, "frontend", "index.template.html"), encoding="utf-8").read()
out = tpl.replace("/*VOCAB*/", "const VOCAB = " + json.dumps(vocab, ensure_ascii=False) + ";")
open(os.path.join(HERE, "frontend", "index.html"), "w", encoding="utf-8").write(out)
print("frontend/index.html", len(out), "bytes")
