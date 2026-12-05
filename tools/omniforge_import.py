# -*- coding: utf-8 -*-
"""Imports the OmniForge Krea2 MegaStyles catalogs into crispz's OWN prompt systems
(styles/*.json and wildcards/*.txt), so the ComfyUI custom node is not needed.

WHY THIS EXISTS: OmniForge ships as a ComfyUI custom node, but the valuable part is not
the node -- it is the data: 1500 style recipes plus ~17.5k structured records (locations,
events, creatures, protagonists, villains, costumes, props, cameras, palettes...). crispz
already has two systems that consume exactly that shape:

  styles/*.json   Fooocus format {name, prompt with {prompt}, negative_prompt}
                  -> cz_prompt._load_styles() globs the folder, so a dropped file
                     appears in the style picker with no code change.
  wildcards/*.txt one option per line, used as __name__ in a prompt
                  -> nested and REPRODUCIBLE PER SEED, which is what OmniForge's
                     "Random All Styles" / "Balanced Random Families" modes do, except
                     native to crispz and replayable from the sidecar's seed.

So the node's randomization is reproduced by the wildcards, and its deliberate style
picking by the style files. Nothing from ComfyUI is required at runtime.

LICENSING -- READ THIS: the Civitai page for OmniForge Krea2 MegaStyles (model 2793545,
by salvoanna21) states allowDerivatives=False and allowNoCredit=False. The files this
script WRITES are therefore a local convenience, not redistributable:

  * wildcards/*.txt            already gitignored (only wildcards/example.txt is tracked)
  * styles/omniforge_*.json    needs the .gitignore rule this script reminds you about

Keep both out of the repo and credit the author if you publish anything made with them.
This script (our code) is versioned; its output (their data) is not.

Run:
    .venv/Scripts/python tools/omniforge_import.py --src "<OmniForge folder>"
    .venv/Scripts/python tools/omniforge_import.py --src "<...>" --dry-run
    .venv/Scripts/python tools/omniforge_import.py --src "<...>" --only styles
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Catalogs whose `name` is not a usable prompt fragment on its own, or that are rule
# tables rather than pick-lists. Skipped for wildcards.
SKIP_STEMS = {
    "anti_repeat_rules", "compatibility_rules", "narrative_rules", "rarity_rules",
}

# Prefix on generated wildcard files: keeps them grouped in the picker and makes an
# accidental collision with a Fooocus wildcard impossible.
WC_PREFIX = "of-"

# Catalog stems whose file name reads badly as a wildcard call (__of-styles-catalog__).
WC_RENAME = {"styles_catalog": "style"}


def _wildcards_dir():
    """The dir the APP actually reads, resolved like cz_prompt does (env -> prefs ->
    config -> ./wildcards). It matters: a shared library across crispz forks is normal
    (crispz-krea2 pointing at crispz-studio/wildcards), and writing to ./wildcards then
    puts 45 files somewhere nothing ever reads. Read directly rather than importing
    cz_prompt, so this script stays runnable with -I on untrusted input."""
    v = (os.environ.get("WILDCARDS_DIR") or "").strip()
    if v:
        return v
    for fn in ("preferences.json", "config.txt"):
        try:
            with open(os.path.join(HERE, fn), "r", encoding="utf-8") as f:
                v = str(json.load(f).get("wildcards_dir") or "").strip()
            if v:
                return v
        except Exception:
            pass
    return os.path.join(HERE, "wildcards")


def _find_packs(src):
    """Accepts the download root, the custom_nodes folder, or the node folder itself."""
    for cand in (
        os.path.join(src, "packs"),
        os.path.join(src, "custom_nodes", "ComfyUI_OmniForge_Krea2_MegaStyles_v6", "packs"),
    ):
        if os.path.isdir(cand):
            return cand
    # last resort: the first packs/ dir anywhere under src
    for root, dirs, _ in os.walk(src):
        if "packs" in dirs:
            return os.path.join(root, "packs")
    return None


def _load_list(path):
    """A catalog is a JSON list of dicts. Anything else -> None (skipped)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"  !! {os.path.basename(path)}: unreadable ({e})")
        return None
    if not isinstance(data, list) or not data or not isinstance(data[0], dict):
        return None
    return data


def _slug(s):
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")


def _write_text(path, lines, dry):
    lines = sorted({l.strip() for l in lines if l and l.strip()})
    if not lines:
        return 0
    if not dry:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


def _write_json(path, records, dry):
    if not records:
        return 0
    if not dry:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return len(records)


def do_styles(packs, dry):
    """styles_catalog.json -> one styles/omniforge_<family>.json per family.

    Split per family because a single 1500-entry file would be one unbrowsable blob in
    the dropdown; the "OF <family>: <name>" prefix then clusters them on sort.
    """
    path = os.path.join(packs, "styles", "styles_catalog.json")
    data = _load_list(path)
    if data is None:
        print("styles: styles_catalog.json not found or not a catalog -> skipped")
        return 0, 0
    by_family = {}
    for s in data:
        body = (s.get("style_prompt") or s.get("description") or "").strip()
        name = (s.get("name") or "").strip()
        if not body or not name:
            continue
        fam = (s.get("family_label") or s.get("family") or "Misc").strip()
        by_family.setdefault(fam, []).append({
            # The subject first, the style after: Krea 2 reads natural language, and the
            # style text is written as a standalone instruction ("Keep the rendering...").
            "name": f"OF {fam}: {name}",
            "prompt": "{prompt}. " + body,
            "negative_prompt": "",
        })
    total, files = 0, 0
    sdir = os.path.join(HERE, "styles")
    for fam, recs in sorted(by_family.items()):
        out = os.path.join(sdir, f"omniforge_{_slug(fam)}.json")
        n = _write_json(out, sorted(recs, key=lambda r: r["name"]), dry)
        if n:
            files += 1
            total += n
            print(f"  styles/{os.path.basename(out)}: {n} styles")
    return total, files


def do_wildcards(packs, dry, wdir):
    """Every catalog -> wildcards/of-<stem>.txt, plus per-family style wildcards.

    Generic on purpose: any list-of-dicts-with-a-name under packs/ becomes a pick-list,
    so a future OmniForge pack is picked up without touching this script.
    """
    total, files = 0, 0
    for root, _, names in os.walk(packs):
        for fn in sorted(names):
            if not fn.lower().endswith(".json"):
                continue
            stem = os.path.splitext(fn)[0]
            if stem in SKIP_STEMS:
                continue
            data = _load_list(os.path.join(root, fn))
            if data is None:
                continue
            vals = [str(r.get("name") or "").strip() for r in data]
            out = os.path.join(wdir, f"{WC_PREFIX}{_slug(WC_RENAME.get(stem, stem))}.txt")
            n = _write_text(out, vals, dry)
            if n:
                files += 1
                total += n
                print(f"  wildcards/{os.path.basename(out)}: {n} entries")
            # styles also get one pick-list per family: __of-style-anime-manga__
            if stem == "styles_catalog":
                fams = {}
                for r in data:
                    fam = (r.get("family") or "misc").strip()
                    fams.setdefault(fam, []).append(str(r.get("name") or "").strip())
                fam_calls = []
                for fam, vv in sorted(fams.items()):
                    o2 = os.path.join(wdir, f"{WC_PREFIX}style-{_slug(fam)}.txt")
                    n2 = _write_text(o2, vv, dry)
                    if n2:
                        files += 1
                        total += n2
                        fam_calls.append(f"__{WC_PREFIX}style-{_slug(fam)}__")
                        print(f"  wildcards/{os.path.basename(o2)}: {n2} entries")
                # OmniForge's "Balanced Random Families" mode, as one nested wildcard:
                # a line is drawn uniformly among the 12 FAMILIES, and resolving that line
                # draws a style inside it. __of-style__ instead draws flat over all 1500,
                # which over-weights nothing but ignores families. Nesting gives the
                # balanced mode for free -- and reproducible per seed, unlike the node.
                o3 = os.path.join(wdir, f"{WC_PREFIX}style-balanced.txt")
                n3 = _write_text(o3, fam_calls, dry)
                if n3:
                    files += 1
                    total += n3
                    print(f"  wildcards/{os.path.basename(o3)}: {n3} families (nested)")
    return total, files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True,
                    help="the unpacked OmniForge folder (root, custom_nodes/ or the node dir)")
    ap.add_argument("--only", choices=("styles", "wildcards"), default=None,
                    help="import only one of the two (default: both)")
    ap.add_argument("--wildcards-dir", default=None,
                    help="override where wildcards are written (default: the dir the app reads)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written, write nothing")
    a = ap.parse_args(argv)

    packs = _find_packs(a.src)
    if not packs:
        print(f"No packs/ folder found under {a.src!r}.", file=sys.stderr)
        return 2
    print(f"source: {packs}")
    if a.dry_run:
        print("(dry run: nothing is written)")

    st = wc = sf = wf = 0
    if a.only != "wildcards":
        st, sf = do_styles(packs, a.dry_run)
    wdir = a.wildcards_dir or _wildcards_dir()
    if a.only != "styles":
        if not os.path.isdir(wdir):
            print(f"wildcards dir does not exist: {wdir!r}", file=sys.stderr)
            return 2
        print(f"wildcards -> {wdir}")
        wc, wf = do_wildcards(packs, a.dry_run, wdir)

    print(f"\n{st} styles in {sf} file(s), {wc} wildcard entries in {wf} file(s).")
    if st and not a.dry_run:
        print("\nAdd this to .gitignore if it is not there yet (their data, not ours):")
        print("    styles/omniforge_*.json")
    print("Restart the app: the style library is read once at import.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
