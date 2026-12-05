# -*- coding: utf-8 -*-
"""Builds a labelled contact sheet from the thumbnails tools/style_thumbs.py rendered.

WHY: 1500 previews are useful one at a time on hover, and useless for the question you
actually ask -- "what does this FAMILY look like, and which style in it do I want?". A
contact sheet answers that in one image. It reads the already-rendered thumbnails only,
so it needs no GPU and can run while a render batch is still going.

By default it SPREADS the selection across the matched styles rather than taking the
first N: the names are sorted, so the first 12 of a family are usually twelve variants of
one era ("1920s Expressionist ...") and tell you nothing about the family's range.

Run:
    .venv/Scripts/python tools/style_sheet.py --filter "OF Horror"
    .venv/Scripts/python tools/style_sheet.py --filter "OF Anime" --cols 4 --cell 320
    .venv/Scripts/python tools/style_sheet.py --filter "OF " --count 24 --out all.jpg
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

BG = (22, 22, 26)
FG = (232, 232, 236)
DIM = (150, 150, 158)


def _font(size):
    from PIL import ImageFont
    for name in ("segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", default="OF ", help="only styles whose name contains this")
    ap.add_argument("--count", type=int, default=12, help="how many cells (default 12)")
    ap.add_argument("--cols", type=int, default=4, help="columns (default 4)")
    ap.add_argument("--cell", type=int, default=320, help="cell side in px (default 320)")
    ap.add_argument("--first", action="store_true",
                    help="take the first N instead of spreading across the family")
    ap.add_argument("--out", default=None, help="output path (default: a name from --filter)")
    a = ap.parse_args(argv)

    from PIL import Image, ImageDraw
    import cz_prompt
    import cz_ui

    names = sorted(n for n in cz_prompt.STYLES if a.filter.lower() in n.lower())
    have = [(n, cz_ui._style_sample(n)) for n in names]
    have = [(n, p) for n, p in have if p]
    if not have:
        print(f"No thumbnail rendered yet for {a.filter!r} "
              f"({len(names)} style(s) matched). Run tools/style_thumbs.py first.",
              file=sys.stderr)
        return 2
    print(f"{len(names)} style(s) matched, {len(have)} with a thumbnail.")

    if not a.first and len(have) > a.count:
        step = len(have) / float(a.count)
        have = [have[int(i * step)] for i in range(a.count)]
    else:
        have = have[:a.count]

    cols = max(1, a.cols)
    rows = (len(have) + cols - 1) // cols
    cell, pad, lab = a.cell, 10, 34
    font, title_font = _font(13), _font(20)
    head = 46
    W = cols * cell + (cols + 1) * pad
    H = head + rows * (cell + lab) + (rows + 1) * pad

    sheet = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(sheet)
    fam = have[0][0].split(":", 1)[0] if ":" in have[0][0] else a.filter.strip()
    d.text((pad, 13), f"{fam}  —  {len(have)} of {len(names)} styles",
           font=title_font, fill=FG)

    for i, (name, path) in enumerate(have):
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = head + pad + r * (cell + lab + pad)
        try:
            im = Image.open(path).convert("RGB")
            im = im.resize((cell, cell), Image.LANCZOS)
            sheet.paste(im, (x, y))
        except Exception as e:
            d.rectangle([x, y, x + cell, y + cell], outline=DIM)
            d.text((x + 8, y + 8), f"unreadable: {e}", font=font, fill=DIM)
        short = name.split(": ", 1)[1] if ": " in name else name
        for j, line in enumerate(_wrap(d, short, font, cell - 6)[:2]):
            d.text((x + 3, y + cell + 4 + j * 15), line, font=font, fill=DIM)

    out = a.out or os.path.join(
        HERE, "out", "style_sheet_" + cz_ui.style_sample_filename(a.filter) + ".jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, "JPEG", quality=90, optimize=True)
    print(f"{out}  ({W}x{H})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
