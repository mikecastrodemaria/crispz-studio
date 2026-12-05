# -*- coding: utf-8 -*-
"""Renders the hover-preview thumbnails the Styles tab already looks for.

WHY: the preview machinery is ALREADY in the UI -- build_ui() maps style_name ->
styles/samples/<stem>.jpg into the injected JS, and hovering a style shows it. What was
missing is the images: styles/samples/ ships empty, so nothing previews. For an imported
catalog (1500 OmniForge styles) there is no upstream thumbnail pack at all, so the only
way to get one is to render it.

METHOD: one FIXED subject and one FIXED seed through every style, so the grid shows the
style's effect and nothing else -- change the subject or the seed between two styles and
the comparison is worthless. Small and few-stepped on purpose: a preview, not a render.

COST -- the offload mode decides everything. MEASURED on the Krea 2 fork (2026-12-05,
RTX 5090, Krea-2-Turbo float8, 512px/8 steps):

    CZ_OFFLOAD=model (the 'auto' pick)   ~50   s/img   -> ~20 h for 1500
    CZ_OFFLOAD=none                      ~4.3  s/img   -> ~1 h 50 for 1500

A TWELVEFOLD difference, and it is the single thing that decides whether this is an
overnight job or a lunch break. With offload=model the denoise loop is only ~11 s of the
~50; the rest is moving the transformer between CPU and GPU on EVERY call. Set
CZ_OFFLOAD=none and the weights stay resident, and that overhead is gone.

Those numbers are Krea 2's, not Z-Image's: the model, its size and its quantization all
differ here, so MEASURE YOUR OWN with --limit 5 before launching the catalog. The ratio
between the two offload modes is what carries over, not the absolute rate.

    $env:CZ_OFFLOAD="none"   # PowerShell
    CZ_OFFLOAD=none          # bash

Careful: 'none' SKIPS the auto free-VRAM test. On a smaller card the model spills into
shared RAM and renders 50-100x slower with no error at all -- so check the printed rate on
the second or third image before walking away. --size 384 / --steps 6 is a further lever,
invisible at thumbnail size.

It is INCREMENTAL -- an existing thumbnail is skipped, so Ctrl-C and re-run resumes.
ALWAYS measure your own rate with --limit 5 before committing to the whole catalog; the
printed s/img includes the one-off model load on the first image, so read the rate off the
second one onward.

Run:
    .venv/Scripts/python tools/style_thumbs.py --filter "OF " --limit 12
    .venv/Scripts/python tools/style_thumbs.py --filter "OF "
    .venv/Scripts/python tools/style_thumbs.py --list
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# A neutral subject: a figure, a material, a background and a light, so a style has
# something to act on in every family (a portrait makes architecture styles meaningless,
# a landscape makes character styles meaningless).
DEFAULT_SUBJECT = ("a lone figure in a long coat standing on a stone bridge, "
                   "a distant city behind, late afternoon light")
DEFAULT_SEED = 777


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", default="", help="only styles whose name contains this (e.g. \"OF \")")
    ap.add_argument("--limit", type=int, default=0, help="stop after N renders (0 = no limit)")
    ap.add_argument("--spread", type=int, default=0,
                    help="render N styles SPREAD across the matches instead of the first N "
                         "(names are sorted, so the first N of a family are usually N "
                         "variants of one era and show nothing of its range)")
    ap.add_argument("--size", type=int, default=512, help="thumbnail side in px (default 512)")
    ap.add_argument("--steps", type=int, default=8, help="steps (default 8, Turbo)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"fixed seed (default {DEFAULT_SEED})")
    ap.add_argument("--subject", default=DEFAULT_SUBJECT, help="the fixed subject sent through every style")
    ap.add_argument("--quality", type=int, default=82, help="JPEG quality (default 82)")
    ap.add_argument("--redo", action="store_true", help="re-render thumbnails that already exist")
    ap.add_argument("--list", action="store_true", help="list what WOULD be rendered, render nothing")
    a = ap.parse_args(argv)

    import cz_prompt
    import cz_ui  # for the one canonical thumbnail stem, shared with the UI reader

    names = [n for n in cz_prompt.STYLES if a.filter.lower() in n.lower()]
    if not names:
        print(f"No style matches {a.filter!r}.", file=sys.stderr)
        return 2

    out_dir = os.path.join(HERE, "styles", "samples")
    todo = []
    for n in sorted(names):
        dest = os.path.join(out_dir, cz_ui.style_sample_filename(n) + ".jpg")
        if a.redo or not os.path.isfile(dest):
            todo.append((n, dest))

    print(f"{len(names)} style(s) matched, {len(todo)} to render "
          f"({len(names) - len(todo)} already done).")
    if a.spread and len(todo) > a.spread:
        step = len(todo) / float(a.spread)
        todo = [todo[int(i * step)] for i in range(a.spread)]
        print(f"--spread {a.spread} -> rendering {len(todo)} across the range.")
    if a.limit:
        todo = todo[:a.limit]
        print(f"--limit {a.limit} -> rendering {len(todo)}.")
    if a.list:
        for n, d in todo[:40]:
            print(f"  {n}  ->  {os.path.basename(d)}")
        if len(todo) > 40:
            print(f"  ... and {len(todo) - 40} more")
        return 0
    if not todo:
        print("Nothing to do.")
        return 0

    os.makedirs(out_dir, exist_ok=True)
    import cz_pipeline

    done = failed = 0
    t0 = time.time()
    marks = []  # seconds per image; marks[0] carries the one-off model load
    for i, (name, dest) in enumerate(todo, 1):
        t_img = time.time()
        # The style wraps the subject exactly as a real generation would, so the preview
        # cannot drift from what picking that style actually does.
        prompt, negative = cz_prompt._apply_styles(a.subject, "", [name])
        try:
            imgs = cz_pipeline.generate(prompt, a.size, a.size, a.steps, a.seed,
                                        negative_prompt=negative)
            img = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
            img.convert("RGB").save(dest, "JPEG", quality=a.quality, optimize=True)
            done += 1
        except KeyboardInterrupt:
            print("\nInterrupted. Re-run to resume (existing thumbnails are skipped).")
            break
        except Exception as e:
            failed += 1
            print(f"  !! {name}: {e}")
            continue
        marks.append(time.time() - t_img)
        # The model load lands ENTIRELY on image 1, so a cumulative average reads far too
        # slow for hours (measured: 41.6 s/img announced while the steady rate was 4.3).
        # Estimate on the last 20 images instead, never counting the first.
        recent = (marks[1:] or marks)[-20:]
        rate = sum(recent) / len(recent)
        print(f"[{i}/{len(todo)}] {name}  ({rate:.1f}s/img, "
              f"~{rate * (len(todo) - i) / 60:.0f} min left)")

    print(f"\n{done} rendered, {failed} failed, in {(time.time() - t0) / 60:.1f} min.")
    print("Restart the app: the thumbnail map is built once in build_ui().")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
