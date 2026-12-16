"""Render docs/demo.png: the example letter with the evidence belegt found, next to the
extracted claims and the verdicts. Uses the real `verify` output (character offsets).

    python docs/render_demo.py   # needs playwright with a Chromium browser
"""

import html
import os
import json
from pathlib import Path

from belegt import Claim, ValueType, verify

ROOT = Path(__file__).resolve().parent.parent
LETTER = (ROOT / "examples/letter.txt").read_text(encoding="utf-8")
CLAIMS = [
    Claim(field=c["field"], type=ValueType(c["type"]), value=c["value"], quote=c["quote"])
    for c in json.loads((ROOT / "examples/claims.json").read_text(encoding="utf-8"))
]

NOTES = {
    "steuernummer": "found despite OCR damage: <i>rn</i> read for <i>m</i>, the letter O for zero",
    "betrag": "the amount is in the cited sentence",
    "frist": "the model returned the letter date; the cited sentence says 15. März 2026",
    "einspruch": "this sentence is not in the letter",
}
SHOWN = {"steuernummer": "34/815/08150", "betrag": "1.234,56 €", "frist": "02.03.2026",
         "einspruch": "Einspruch innerhalb eines Monats möglich"}  # fmt: skip


def marks(results) -> list[tuple[int, int, str]]:
    """(start, end, css class) for every piece of evidence, from belegt's offsets."""
    out = []
    for r in results:
        if r.span is None:
            continue
        if r.claim.field == "steuernummer":
            out.append((r.span.start, r.span.end, "ok"))
        elif r.claim.field == "betrag":
            i = LETTER.index("1.234,56 €", r.span.start)
            out.append((i, i + len("1.234,56 €"), "ok"))
        elif r.claim.field == "frist":
            i = LETTER.index("15. März", r.span.start)
            out.append((i, i + len("15. März\n2026"), "real"))
    i = LETTER.index("02.03.2026")
    out.append((i, i + len("02.03.2026"), "bad"))  # what the model copied instead
    return sorted(out)


def letter_html(results) -> str:
    pieces, pos = [], 0
    for start, end, cls in marks(results):
        pieces.append(html.escape(LETTER[pos:start]))
        pieces.append(f'<mark class="{cls}">{html.escape(LETTER[start:end])}</mark>')
        pos = end
    pieces.append(html.escape(LETTER[pos:]))
    return "".join(pieces)


def card(r) -> str:
    ok = r.supported
    return f"""<div class="card {'good' if ok else 'fail'}">
      <div class="head"><span class="icon">{'✔' if ok else '✘'}</span>
        <span class="field">{r.claim.field}</span><span class="val">{html.escape(SHOWN[r.claim.field])}</span></div>
      <div class="reason">{r.reason.value}</div>
      <div class="note">{NOTES[r.claim.field]}</div></div>"""


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body {{ margin: 0; background: #f6f5f1; font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
       color: #1d1d1d; }}
.wrap {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 22px; padding: 24px; width: 1100px; }}
h2 {{ font-size: 13px; letter-spacing: .06em; text-transform: uppercase; color: #6b6b6b; margin: 0 0 8px; }}
pre {{ margin: 0; padding: 18px 20px; background: #fffdf7; border: 1px solid #ddd8c8; border-radius: 6px;
      font: 14px/1.6 "DejaVu Sans Mono", monospace; white-space: pre-wrap;
      box-shadow: 0 1px 3px rgba(0,0,0,.06); }}
mark {{ border-radius: 3px; padding: 1px 2px; }}
mark.ok {{ background: #cdeccf; }}
mark.real {{ background: #fde9b8; }}
mark.bad {{ background: #f8cccc; text-decoration: line-through #b3261e 2px; }}
.card {{ background: #fff; border: 1px solid #ddd; border-left: 5px solid; border-radius: 6px;
        padding: 10px 14px; margin-bottom: 10px; }}
.card.good {{ border-left-color: #2e7d32; }} .card.fail {{ border-left-color: #b3261e; }}
.head {{ display: flex; gap: 10px; align-items: baseline; }}
.icon {{ font-weight: 700; }} .good .icon {{ color: #2e7d32; }} .fail .icon {{ color: #b3261e; }}
.field {{ font-weight: 600; }} .val {{ font-family: "DejaVu Sans Mono", monospace; font-size: 13.5px; color: #333; }}
.reason {{ font-family: "DejaVu Sans Mono", monospace; font-size: 12.5px; color: #555; margin-top: 2px; }}
.note {{ font-size: 13.5px; color: #333; margin-top: 2px; }}
.legend {{ font-size: 12.5px; color: #555; margin-top: 10px; }}
.legend mark {{ margin-right: 4px; }}
.badlegend {{ background: #f8cccc; border-radius: 3px; padding: 1px 4px; }}
</style></head><body><div class="wrap">
<div><h2>Scanned letter (OCR text)</h2><pre>{letter}</pre>
<div class="legend"><mark class="ok">grounded</mark> <mark class="real">the actual deadline</mark>
<span class="badlegend">what the LLM copied</span></div></div>
<div><h2>LLM extraction, checked by belegt</h2>{cards}</div>
</div></body></html>"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    results = verify(LETTER, CLAIMS)
    page = PAGE.format(letter=letter_html(results), cards="".join(card(r) for r in results))
    out = ROOT / "docs/demo.png"
    with sync_playwright() as p:
        exe = os.environ.get("CHROMIUM")  # a system Chromium, if Playwright has none of its own
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = b.new_page(viewport={"width": 1148, "height": 400}, device_scale_factor=2)
        pg.set_content(page)
        pg.locator(".wrap").screenshot(path=str(out))
        b.close()
    print(out)


if __name__ == "__main__":
    main()
