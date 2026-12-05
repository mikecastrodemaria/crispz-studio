"""Unit tests for the style thumbnail stem (cz_ui.style_sample_filename).

THE BUG THIS GUARDS: the legacy stem only mapped ' ' and '-' to '_', leaving ':' and '&'
untouched. ':' is ILLEGAL in a Windows filename, so any style whose name carries one --
every entry of an imported catalog, e.g. "OF Anime & Manga: ..." -- could never have a
preview, whatever was dropped in styles/samples/. The reader (cz_ui._style_sample) and
the writer (tools/style_thumbs.py) must also agree on ONE stem, or thumbnails are written
where nothing looks for them.

Run:  .venv/Scripts/python tests/test_style_samples.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_ui as U  # noqa: E402

# Characters a filesystem refuses (Windows) or that make quoting a path a chore.
ILLEGAL = set(':*?"<>|/\\')


def test_stem_has_no_illegal_character():
    name = "OF Anime & Manga: 1970s Broadcast Apocalyptic Cel Anime"
    stem = U.style_sample_filename(name)
    assert not (set(stem) & ILLEGAL), stem
    assert stem == "of_anime_manga_1970s_broadcast_apocalyptic_cel_anime", stem


def test_stem_is_collapsed_and_trimmed():
    # runs of separators collapse to one, and no leading/trailing '_'
    assert U.style_sample_filename("  A -- B & C: D  ") == "a_b_c_d"
    assert U.style_sample_filename(":::") == ""


def test_stem_keeps_alphanumerics_and_is_lowercased():
    assert U.style_sample_filename("MK Chromolithography") == "mk_chromolithography"
    assert U.style_sample_filename("SAI Anime") == "sai_anime"


def test_stem_is_unique_across_the_whole_style_library():
    """Two different styles must not collapse onto the same file: the second render would
    silently overwrite the first and the picker would show one style's preview for both."""
    import cz_prompt
    stems = {}
    for n in cz_prompt.STYLES:
        s = U.style_sample_filename(n)
        assert s not in stems, f"collision: {n!r} and {stems[s]!r} -> {s!r}"
        stems[s] = n


def test_none_and_empty_do_not_raise():
    assert U.style_sample_filename(None) == ""
    assert U.style_sample_filename("") == ""
    assert U._style_sample("a style that has no thumbnail at all") is None
    assert U._style_sample(None) is None


def test_reader_accepts_the_writer_s_stem():
    """The contract between tools/style_thumbs.py and the UI: a file written at
    style_sample_filename(name) + '.jpg' is found by _style_sample(name)."""
    name = "OF Painting & Fine Art: Baroque Melancholic Watercolor"
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "styles", "samples")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, U.style_sample_filename(name) + ".jpg")
    created = not os.path.isfile(p)
    if created:
        with open(p, "wb") as f:
            f.write(b"not a real jpeg, only the path matters here")
    try:
        assert U._style_sample(name) == p
    finally:
        if created:
            os.remove(p)


if __name__ == "__main__":
    for fn in (test_stem_has_no_illegal_character,
               test_stem_is_collapsed_and_trimmed,
               test_stem_keeps_alphanumerics_and_is_lowercased,
               test_stem_is_unique_across_the_whole_style_library,
               test_none_and_empty_do_not_raise,
               test_reader_accepts_the_writer_s_stem):
        fn()
        print(f"OK {fn.__name__}")
    print("All style sample tests passed.")
