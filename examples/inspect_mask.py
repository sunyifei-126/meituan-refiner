"""Write a standalone, selectable attention matrix computed by the ranker's own mask."""

import argparse
from pathlib import Path

import torch

from refiner.masking import visibility

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#eff4f6;color:#172a3e;font:16px/1.45 system-ui,sans-serif}
main{max-width:920px;margin:4vh auto;padding:0 18px}
small{color:#08705e;font-weight:750;letter-spacing:.16em}
h1{font-size:clamp(24px,4vw,38px);letter-spacing:-.035em;margin:4px 0}
p{margin:5px 0 18px;color:#40576a}
section{background:white;border-radius:16px;padding:18px;box-shadow:0 5px 24px #1d3e5410;overflow:auto}
.matrix{min-width:630px}
.row{display:grid;grid-template-columns:112px repeat(12,1fr);gap:4px;margin:4px 0;
  align-items:center;font-size:13px;font-weight:650;text-align:center}
label.row{cursor:pointer;border-radius:6px;padding:3px 0}
.row span:first-child{text-align:left;padding-left:6px}
i{background:#edf1f3;color:#b5c3ce;border-radius:4px;font-style:normal;padding:5px}
i.on{background:#c7e8e0;color:#126656}
label:hover{outline:1px solid #7ca699}
input{position:absolute;opacity:0;width:1px}
input:focus-visible+label{outline:3px solid #dd9012}
input:checked+label{background:#173654;color:white}
input:checked+label i.on{background:#006e60;color:white}
input:checked+label i.off{background:#314e68;color:#7591a6}
aside{display:none;font-size:16px;color:#173654;padding:16px 4px 4px}
footer{font-size:14px;margin-top:18px;color:#40576a}
"""


def render():
    torch.set_num_threads(1)
    history = torch.ones(1, 3, dtype=torch.bool)
    pair = torch.ones(1, 2, dtype=torch.bool)
    allowed = visibility(history, pair, pair, 2)[0].tolist()
    labels = ["U", "H1", "H2", "H3", "A", "B", "Q1", "Q2", "A1", "B1", "A2", "B2"]
    rules = []
    rows = []
    details = []
    for i, (name, line) in enumerate(zip(labels, allowed, strict=True)):
        cells = "".join('<i class="on">✓</i>' if v else '<i class="off">·</i>' for v in line)
        keys = ", ".join(x for x, v in zip(labels, line, strict=True) if v)
        selected = "checked" if name == "A2" else ""
        rows.append(
            f'<input type="radio" id="r{i}" name="row" aria-label="{name}" {selected}>'
            f'<label class="row" for="r{i}"><span>{name}</span>{cells}</label>'
        )
        details.append(f'<aside id="d{i}"><b>{name} reads</b> {keys}</aside>')
        rules.append(f"#r{i}:checked ~ #d{i} {{display:block}}")
    header = "".join(f"<span>{k}</span>" for k in labels)
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Refiner | Candidate isolation</title><style>{STYLE}{"".join(rules)}</style>
<main><small>REFINER / ATTENTION</small>
<h1>Which tokens can a candidate see?</h1>
<p>Select a row to inspect its visible keys. A2 can read A and A1, while B stays hidden.</p>
<section><div class="matrix"><div class="row"><span>Query ↓ Key →</span>{header}</div>
{"".join(rows)}{"".join(details)}</div></section>
<footer>U · context &nbsp; H1–H3 · history &nbsp; A, B · candidates &nbsp; Q1, Q2 · history queries
<br>A1, B1 and A2, B2 · candidate states at steps one and two. A check mark means visible.</footer>
</main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output
    if target.suffix != ".html":
        parser.error("choose an HTML output")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(), encoding="utf-8")
