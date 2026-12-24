"""crispz-studio - the Gradio interface (build_ui) + the UI handlers + the shared
orchestration (run / _editor_* / presets / timing), extracted from app.py (step 8).

This module wires up all the cz_* (core/pipeline/esrgan/face/prompt/ollama/imageio/
assets/assetbrowser). It must NEVER import app nor cz_cli (the anti-circular rule: the UI
imports the rest, the rest does not import the UI). The CLI/server live in cz_cli.py and
import this module.

"""

import os
import sys
import gc
import io
import random
import threading
import contextvars
import warnings

# Silences the Gradio DeprecationWarnings "pass theme/css/js to launch() instead":
# launch() does NOT accept them yet in Gradio 5.x (an early warning for Gradio 6), so they
# stay in Blocks(...) and only the startup noise is cut.
warnings.filterwarnings(
    "ignore", category=DeprecationWarning,
    message=r"The '(theme|css|js)' parameter in the Blocks constructor will be removed")
import base64
import csv
import glob
import time
import functools
import uuid
import datetime
import numpy as np
import torch
from PIL import Image, ImageChops
import gradio as gr

# AVIF/HEIC input support (without it, the .avif: PIL.UnidentifiedImageError).
try:
    import pillow_avif  # noqa: F401  registers the AVIF opener in PIL
except Exception:
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except Exception:
        pass

# A gr.ImageEditor keeps its background in %TEMP%\gradio\...\background.png. Should that
# file become unreadable (a Windows Temp cleanup / an antivirus during a long session),
# Gradio blows up with PIL.UnidentifiedImageError in the event's PRE-PROCESSING -- before our
# handlers, so it cannot be caught app-side: EVERY Generate click fails until the user drops
# the image again. We degrade to 'no image' + a clear log.
try:
    from gradio.components import image_editor as _cz_ge
    _cz_orig_cafi = _cz_ge.ImageEditor.convert_and_format_image

    def _cz_safe_cafi(self, file):
        try:
            return _cz_orig_cafi(self, file)
        except Exception as _e:
            print(f"[crispz] image input dropped (stale/unreadable Gradio temp file: {_e}) "
                  "- re-drop the image in the editor", flush=True)
            return None

    _cz_ge.ImageEditor.convert_and_format_image = _cz_safe_cafi
except Exception:
    pass


# _disable_brotli -> cz_cli.py (used only when launching the UI).

# The foundation (config, paths, defaults, logging, device) -> cz_core.py
import cz_core
from cz_core import (  # noqa: E402,F401
    APP_VERSION,
    HERE, PREFS_PATH, CONFIG_PATH, CONFIG_SAMPLE_PATH,
    DEFAULT_MODEL, DEFAULT_FACTOR, DEFAULT_DENOISE, DEFAULT_STEPS, DEFAULT_TILE,
    DEFAULT_OVERLAP, DEFAULT_REFINE_TILE, DEFAULT_REFINE_OVERLAP, DEFAULT_SAVE_MODE,
    REFINE_TILE_CHOICES,
    DEFAULT_OUTPUT_DIR, DEFAULT_OUTPUT_FORMAT, SUPPORTED_FORMATS, IMG_EXTS,
    DEFAULT_BASE_REPO, DEFAULT_ESRGAN_DIR,
    CONFIG, MODEL_PROFILES, DEFAULT_MODEL_PROFILE, profile_for_model,
    DESCRIBE_INSTRUCTION, IMPROVE_INSTRUCTION, COMPOSE_INSTRUCTION,
    DEVICE, DTYPE, VERBOSE,
    _load_config, _load_prefs_raw, _save_prefs_keys, _prefs, _is_single_file,
    _parse_log_level, _LOG_NAMES, set_log_level, _log, _dbg, _pil_to_b64_jpeg,
    set_hf_token, hf_token_is_set,
)

# "Use case" presets -> automatic settings. Only the keys present are applied, the rest
# is left as it is. Used by the UI (_apply_preset) and by the CLI (--preset).
PRESETS = {
    "Custom": {},
    # ComfyUI Ultimate SD Upscale-style settings (x2, 1024 tiles, a low denoise). The
    # presets NO LONGER touch the offload (except Low VRAM): forcing 'none' overwrote the
    # verdict of the 'auto' VRAM test and froze the 20 GB cards (a shared-RAM spill).
    "Benchmark (fast)":    {"factor": 2.0, "denoise": 0.12, "steps": 12, "tile": 1024, "overlap": 32,
                            "refine_tile": 1024, "refine_overlap": 64},
    "Photo (balanced)":    {"factor": 2.0, "denoise": 0.30, "steps": 12, "refine_tile": 0},
    "Subtle (clean-up)":   {"factor": 2.0, "denoise": 0.12, "steps": 16, "refine_tile": 0},
    "Detailed (creative)": {"factor": 2.0, "denoise": 0.40, "steps": 16},
    "Portrait (faces)":    {"factor": 2.0, "denoise": 0.22, "steps": 14},
    "4K (tiled)":          {"factor": 4.0, "denoise": 0.20, "steps": 12, "tile": 1024, "overlap": 32,
                            "refine_tile": 1024, "refine_overlap": 64},
    "Low VRAM (8-12GB)":   {"denoise": 0.30, "steps": 12, "tile": 512, "refine_tile": 1024, "refine_overlap": 64, "cpu_offload": "sequential"},
}
# an internal param -> a CLI flag, to apply a preset without overriding an explicit flag.
PRESET_FLAGMAP = {
    "factor": "--factor", "denoise": "--denoise", "steps": "--steps", "tile": "--tile",
    "overlap": "--overlap", "refine_tile": "--refine-tile", "refine_overlap": "--refine-overlap",
    "cpu_offload": "--cpu-offload",
}

# Fooocus-style aspect ratios. label -> (width, height) in multiples of 16.
ASPECT_RATIOS = {
    "1024 x 1024  (1:1)":  (1024, 1024),
    "1280 x 1024  (5:4)":  (1280, 1024),
    "1024 x 1280  (4:5)":  (1024, 1280),
    "1152 x 896  (9:7)":   (1152, 896),
    "896 x 1152  (7:9)":   (896, 1152),
    "1280 x 960  (4:3)":   (1280, 960),
    "960 x 1280  (3:4)":   (960, 1280),
    "1216 x 832  (3:2)":   (1216, 832),
    "832 x 1216  (2:3)":   (832, 1216),
    "1536 x 1024  (3:2)":  (1536, 1024),
    "1024 x 1536  (2:3)":  (1024, 1536),
    "1344 x 768  (16:9)":  (1344, 768),
    "768 x 1344  (9:16)":  (768, 1344),
    "1536 x 864  (16:9)":  (1536, 864),
    "864 x 1536  (9:16)":  (864, 1536),
    "1536 x 640  (21:9)":  (1536, 640),
    "640 x 1536  (9:21)":  (640, 1536),
}
# A list sorted from the squarest to the widest, each format followed by its portrait
# counterpart. The 1536 entries (3:2, 16:9) and the 5:4 / 4:3 ones are EXACT ratios, the ones
# read on CivitAI/ComfyUI recipes -- unlike the 832x1216 / 768x1344 / 1536x640 inherited from
# Fooocus, which are only approximations (kept as they are: existing presets and seeds rely
# on them; 640x1536 follows the same convention as its landscape counterpart rather than
# introducing a second label). Everything is a multiple of 16.
# Cost: 1.0 to 1.6 Mpix. Beyond ~1.3 Mpix it is slower, and a model trained around a million
# pixels can drift in composition there (a duplicated subject) -- to be chosen when the
# recipe you follow asks for it, not by default.
# Live preview: how often the Generate handler looks at the denoise's slot for a new
# frame. No ceiling is needed -- the loop ends when the render thread does.
_LIVE_PREVIEW_POLL = 0.25

# Bounds of the numeric controls, declared ONCE: the sliders are built from this table and
# every path that WRITES into them (PNG Info, a preset file) clamps through _clamp_ui.
#
# Gradio validates a slider on PREPROCESS, i.e. on the NEXT submit -- so an out-of-range
# value injected here does not fail where it came from, it makes the next Generate die on
# "Value 12 is greater than maximum value 8.0" with nothing pointing back at the import.
# An A1111/Civitai image carries CFG 7-12, 50 steps or a 2560px side as a matter of course.
_UI_BOUNDS = {
    "width": (256, 2048),
    "height": (256, 2048),
    "gen_steps": (2, 40),
    "guidance": (0.0, 20.0),      # a Base checkpoint at CFG 12 is an ordinary recipe
    "image_number": (1, 30),
}


def _clamp_ui(key, v):
    """Clamps `v` to the control's range. Returns (value, note): note is '' when the value
    passed through untouched, otherwise 'CFG 12 -> 8' for the UI to say so instead of
    silently changing what was asked."""
    lo, hi = _UI_BOUNDS.get(key, (None, None))
    if lo is None or v is None:
        return v, ""
    out = min(max(v, lo), hi)
    if out == v:
        return v, ""
    return (type(v)(out) if isinstance(v, (int, float)) else out), f"{v} -> {out}"


# Fooocus-style Performance -> (gen_steps, guidance) for the loaded model.
PERFORMANCE = {
    "Turbo (8 steps)":    (8, 0.0),
    "Quality (20 steps)": (20, 0.0),
    "Base CFG (28 steps)": (28, 4.0),
}
# Styles. Fooocus format: name -> {"prompt": a template with {prompt} (or None),
# "negative_prompt": str}. The real library is loaded from styles/*.json (see _load_styles
# below). This is only a fallback should the folder be missing.
# Styles (Fooocus) + wildcards (__name__) -> cz_prompt.py. The UI handlers stay here.
import cz_prompt
from cz_prompt import (  # noqa: E402,F401
    STYLES, _seed_rng, list_wildcards, _apply_wildcards, _pick_styles, _apply_styles,
    set_wildcards_dir, set_wildcards_in_order, strip_lora_tags,
    resolve_seed, expand_prompt_pair,
)

# Real-ESRGAN (spandrel) + tiled/overlap-add upscale -> cz_esrgan.py. The mutable state
# (ESRGAN_DIR + the cache) lives in that module; app reads the folder through
# cz_esrgan.ESRGAN_DIR.
import cz_esrgan
from cz_esrgan import (  # noqa: E402,F401
    set_esrgan_dir, list_esrgan_models, load_esrgan, esrgan_upscale,
)


def style_sample_filename(name):
    """The ONE canonical thumbnail stem for a style name, shared by the reader below
    and by tools/style_thumbs.py which writes the files.

    Every character that is not a letter or a digit becomes '_'. The old mapping only
    handled ' ' and '-', which left ':' in place -- illegal in a Windows filename, so no
    style whose name carries one (every entry of an imported catalog, e.g.
    "OF Anime & Manga: ...") could ever have a preview, whatever was put in
    styles/samples/."""
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in (name or "").lower())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def _style_sample(name):
    """Path of a style's thumbnail (styles/samples/<stem>.jpg|png|webp) or None.

    The legacy stem is tried first so the Fooocus sample pack already on disk keeps
    working, then the canonical one."""
    try:
        base = os.path.join(HERE, "styles", "samples")
        legacy = (name or "").lower().replace(" ", "_").replace("-", "_")
        for stem in (legacy, style_sample_filename(name)):
            for ext in (".jpg", ".png", ".webp"):
                p = os.path.join(base, stem + ext)
                if os.path.isfile(p):
                    return p
    except Exception:
        pass
    return None


def _style_category_choices():
    """The category filter's choices: "All" + one entry per category, with its count."""
    return ([(f"All categories ({len(STYLES)})", "")]
            + [(f"{cat} ({n})", cat) for cat, n in cz_prompt.style_categories()])


def _filter_styles(query, category, selected):
    """Rebuilds the style list: the ticked styles first, then the ones matching the
    category + the search. Only the CHOICES are sent back -- the value is the browser's:
    this also runs on every tick, and echoing a value read a moment ago would undo a
    second tick made in the meantime."""
    return gr.update(choices=cz_prompt.style_choices(query, category, selected))


# _seed_rng / list_wildcards / _apply_wildcards / _pick_styles / _apply_styles -> cz_prompt.py


# ----------------------------------------------------------------------------
# Ollama (Describe image -> prompt, Improve prompt). + a local BLIP fallback.
# ----------------------------------------------------------------------------
# The Ollama functions -> cz_ollama.py (the _ui_* UI handlers stay here, further down).
import cz_ollama  # noqa: E402
from cz_ollama import (  # noqa: E402,F401
    OLLAMA_URL, OLLAMA_KEEP_ALIVE, OLLAMA_CPU, _ollama_gen_opts, _ollama_http,
    _ollama_vision_models, _ollama_describe, _ollama_improve, _ollama_compose,
    improve_prompt, improve_negative, list_text_models, IMPROVE_ENABLED, OllamaError,
    set_describe_style, describe_style_choices,
)
from cz_core import DESCRIBE_LENGTHS, describe_instruction  # noqa: E402


# Local BLIP captioning (an Ollama fallback), FaceSwap (InsightFace/inswapper) + GFPGAN
# restore, rembg background removal -> cz_face.py. The mutable state (model caches + restore
# settings) lives in that module.
import cz_face
from cz_face import (  # noqa: E402,F401
    _local_caption, _remove_bg, set_faceswap_restore, set_faceswap_quality,
    set_caption_model, _current_caption_kind, OLLAMA_CAPTION_PREFIX,
)


def _faceswap(target_img, source_img):
    """Wrapper: hands the current checkpoints folder (cz_pipeline) to cz_face._faceswap,
    which adds it to the search locations for the inswapper model."""
    return cz_face._faceswap(target_img, source_img, cz_pipeline.CHECKPOINTS_DIR)


def _dl_path(pil, path):
    """For the gallery: returns the PATH of the saved file (-> a download with the real
    unique name instead of 'image') when it exists UNDER the output folder Gradio allows;
    otherwise the PIL image (a preview). A guard rail: never a broken preview when the file
    is outside allowed_paths (a non-default output folder)."""
    if path:
        try:
            ap = os.path.abspath(path)
            root = os.path.abspath(_ab_resolve_dir(DEFAULT_OUTPUT_DIR))
            if os.path.isfile(ap) and (ap == root or ap.startswith(root + os.sep)):
                return ap
        except Exception:
            pass
    return pil

# ----------------------------------------------------------------------------
# Config (persisted in preferences.json next to app.py)
# The order of priority for ESRGAN_DIR and BASE_REPO:
#   1) an environment variable (ESRGAN_DIR / ZIMAGE_MODEL)
#   2) preferences.json
#   3) the default: ./upscale_models  and  Tongyi-MAI/Z-Image-Turbo
# ----------------------------------------------------------------------------
import json  # noqa: F811 (utilise par _load_styles ci-dessous)


# _load_styles / STYLES -> cz_prompt.py (imported at the top).


# CONFIG + the defaults driven by config.txt -> cz_core.py (imported at the top).

# Presets Performance editables via config.txt (performance_presets: nom -> [steps, guidance]).
_BUILT_IN_PERFORMANCE = dict(PERFORMANCE)


def _performance_from_config(cfg):
    """(PERFORMANCE, note) from a config's `performance_presets`. The config's entries
    come first and win on a name; the app's own presets the config does not name are
    APPENDED (a config.txt copied from an older sample used to hide every preset added
    since: seen on crispz-moss, 2026-11-07, ported to the family).
    `performance_presets_merge: false` keeps the config's list alone. note says what was
    appended, or None."""
    raw = cfg.get("performance_presets")
    if not (isinstance(raw, dict) and raw):
        return dict(_BUILT_IN_PERFORMANCE), None
    try:
        perf = {k: (int(v[0]), float(v[1])) for k, v in raw.items()}
    except Exception as e:
        return (dict(_BUILT_IN_PERFORMANCE),
                f"performance_presets in config.txt unreadable ({e}): the app's own presets are used")
    if cfg.get("performance_presets_merge", True) is False:
        return perf, None
    added = [k for k in _BUILT_IN_PERFORMANCE if k not in perf]
    for k in added:
        perf[k] = _BUILT_IN_PERFORMANCE[k]
    note = None
    if added:
        note = ("performance_presets in config.txt names " + str(len(raw)) + " preset(s); the app's "
                + ", ".join(f"'{k}'" for k in added) + " added after them (performance_presets_merge: "
                "false in config.txt keeps only yours)")
    return perf, note


PERFORMANCE, _perf_note = _performance_from_config(CONFIG)
if _perf_note:
    _log(_perf_note)

# MODEL_PROFILES / profile_for_model -> cz_core.py (imported at the top).


# DESCRIBE/IMPROVE/COMPOSE_INSTRUCTION -> cz_core.py (imported at the top).


# _load_prefs_raw / _save_prefs_keys / _is_single_file / _prefs -> cz_core.py.
# The Z-Image core -> cz_pipeline.py: the current model (BASE_REPO/ZIMAGE_TRANSFORMER),
# the checkpoints/loras folders, the active LoRAs, Omni, the pipe caches, offload,
# guidance, stop/progress + generation/orchestration. app reads the state through
# cz_pipeline.NAME and sets cz_pipeline._PROGRESS / cz_pipeline._STOP from the UI
# handlers.
import cz_pipeline
import cz_civitai
import cz_detailer
from cz_pipeline import (  # noqa: E402,F401
    set_guidance, request_stop, set_zimage_model, set_zimage_transformer,
    list_checkpoints, list_loras, set_checkpoints_dir, set_checkpoints_extra_dir,
    resolve_checkpoint, set_loras_dir, lora_keywords, consume_prompt_loras,
    set_omni_model, check_omni_available, set_offload_mode, free_vram, set_loras,
    set_sampler, SAMPLER_CHOICES, set_schedule, SCHEDULE_CHOICES, SCHEDULE_INPUTS,
    _norm_schedule, set_force_ratio,
    generate, generate_omni, inpaint_run, outpaint, outpaint_directions, reframe,
    txt2img_run, process_one, round_to_multiple, _reframe_canvas, _gen_meta,
)

# Mutable state read live from cz_pipeline.* / cz_face.* (LORAS, FACESWAP_RESTORE,
# CHECKPOINTS_DIR, GUIDANCE, _PROGRESS, _STOP, ...). app.py exposes these names as proxies
# (__getattr__) for the smoke test; here we always read cz_pipeline.NAME / cz_face.NAME.


# Logging (LOG_LEVEL / _log / _dbg / set_log_level) -> cz_core.py (imported at the top).
# Note: direct reads of LOG_LEVEL outside cz_core use cz_core.LOG_LEVEL.


# Progress/stop, setters (model/transformer/checkpoints/loras/omni/offload/guidance),
# list_checkpoints/list_loras, lora_keywords, check_omni_available, free_vram +
# generation/orchestration -> cz_pipeline.py (imported at the top). The UI sets
# cz_pipeline._PROGRESS / cz_pipeline._STOP and reads cz_pipeline.NAME for the state.


def apply_preset_to_args(args, raw_argv):
    """Applies a preset to the args fields that were NOT passed explicitly on the CLI
    (an explicit flag always wins over the preset)."""
    preset = PRESETS.get(getattr(args, "preset", None) or "Custom") or {}
    raw = list(raw_argv or [])
    for key, val in preset.items():
        flag = PRESET_FLAGMAP[key]
        if not any(tok == flag or tok.startswith(flag + "=") for tok in raw):
            setattr(args, key, val)


# ----------------------------------------------------------------------------
# Stage 1: Real-ESRGAN through spandrel
# ----------------------------------------------------------------------------
# list_esrgan_models / load_esrgan / _pil_to_tensor / _tensor_to_pil /
# esrgan_upscale -> cz_esrgan.py (imported at the top). ESRGAN_DIR is read there.


# ----------------------------------------------------------------------------
# Z-Image (diffusers, BF16) -> cz_pipeline.py: _ensure_base / get_pipe / _load_omni /
# generate / generate_omni / inpaint_run / outpaint / process_one / txt2img_run +
# round_to_multiple / _reframe_canvas / _make_generator / _refine_* / _gen_meta.
# (imported at the top). _editor_to_image_mask / _editor_img / _crop_input stay here
# (gr.ImageEditor helpers, no pipeline state).
# ----------------------------------------------------------------------------
def _editor_to_image_mask(editor_value):
    """Extracts (image, mask) from a gr.ImageEditor. Mask = the painted area (the
    composite/background diff), white = to be regenerated."""
    if not editor_value:
        return None, None
    bg = editor_value.get("background")
    comp = editor_value.get("composite")
    if bg is None:
        return None, None
    bg = bg.convert("RGB")
    mask = Image.new("L", bg.size, 0)
    if comp is not None:
        diff = ImageChops.difference(comp.convert("RGB"), bg).convert("L")
        mask = diff.point(lambda p: 255 if p > 8 else 0)
    # fallback: the alpha of the painted layers
    for ly in (editor_value.get("layers") or []):
        if ly is not None:
            a = ly.convert("RGBA").split()[-1]
            mask = ImageChops.lighter(mask, a.point(lambda p: 255 if p > 8 else 0))
    return bg, mask


def _editor_img(v):
    """Extracts the PIL image from a gr.ImageEditor (a dict {background,composite,layers})
    or returns the PIL as it is (backward compatibility). Returns the cropped image."""
    if isinstance(v, dict):
        return v.get("composite") or v.get("background")
    return v


def _crop_input(label, height=280):
    """An image input with a Fooocus-style crop, no brush and no layers."""
    return gr.ImageEditor(type="pil", label=label, height=height,
                          sources=["upload", "clipboard"], brush=False, eraser=False,
                          layers=False, transforms=["crop"])


# outpaint / _make_generator / _refine_whole / _feather_mask_np / _refine_tiled /
# process_one / txt2img_run -> cz_pipeline.py (imported at the top).


# I/O image (noms, sauvegarde, metadonnees) -> cz_imageio.py (_gen_meta -> cz_pipeline).
from cz_imageio import (  # noqa: E402,F401
    _now_stamp, _unique_path, _format_filename, build_output_path, _exif_bytes,
    save_image, _list_output_files, _read_image_meta, set_metadata_scheme,
)


# _gen_meta -> cz_pipeline.py (imported at the top; reads the current model/LoRAs).


def _list_folder_images(folder):
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTS)
    )


def _format_timings(t, src_path=None, dst_path=None):
    total = t.get("esrgan", 0.0) + t.get("refine", 0.0)
    parts = []
    if src_path:
        parts.append(f"Source: `{src_path}`")
    parts.append(f"ESRGAN: **{t.get('esrgan', 0.0):.1f}s**  |  Z-Image refine: **{t.get('refine', 0.0):.1f}s**  |  Total: **{total:.1f}s**")
    if dst_path:
        parts.append(f"Saved: `{dst_path}`")
    return "  \n".join(parts)


def _reset_vram_peak():
    """Resets the VRAM peak counter before a run."""
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _report_vram():
    """Prints the run's VRAM peak on stderr. A no-op outside CUDA.

    A stable, parsable format: the line starts with '[VRAM]'.
    allocated = the peak of the PyTorch tensors (max_memory_allocated).
    reserved  = the peak of the PyTorch allocator cache (max_memory_reserved), closer
                to what nvidia-smi sees for this process.
    """
    if DEVICE != "cuda":
        print("[VRAM] no CUDA GPU, measurement skipped.", file=sys.stderr)
        return
    alloc = torch.cuda.max_memory_allocated() / 1024**3
    reserved = torch.cuda.max_memory_reserved() / 1024**3
    print(f"[VRAM] peak allocated: {alloc:.2f} GB | peak reserved: {reserved:.2f} GB",
          file=sys.stderr)


# The last file saved by run() (img2img/upscale). run() keeps its 3-tuple return (used
# by the CLI) -> so the path is exposed here for the UI to offer the real name at download
# time (otherwise Gradio names the PIL preview "image").
_LAST_RUN_DST = None


def run(image, source_folder, esrgan_model, factor, denoise, steps, prompt, seed,
        tile, overlap, save_mode=DEFAULT_SAVE_MODE, output_dir=DEFAULT_OUTPUT_DIR,
        output_format=DEFAULT_OUTPUT_FORMAT, time_log_path=None, print_output=False,
        refine_tile=DEFAULT_REFINE_TILE, refine_overlap=DEFAULT_REFINE_OVERLAP,
        do_esrgan=True, refine_first=False, styles=None):
    """The shared UI / CLI entry point.
    Returns (last_result_PIL, last_source_PIL, report_markdown).
    - If source_folder is an existing folder -> a batch over its images.
    - Otherwise, image is used (a PIL or a str path).
    - print_output: prints the absolute path of every saved image on stdout.
    - refine_tile > 0: switches Z-Image to tiles (4K+, caps the VRAM peak).
    - do_esrgan=False: pure img2img (no ESRGAN, just the Z-Image refine).
    - refine_first=True: refine THEN ESRGAN (diffusion at the native resolution = fast).
    """
    global _LAST_RUN_DST
    _LAST_RUN_DST = None
    if do_esrgan and not esrgan_model:
        raise gr.Error(f"No ESRGAN model found in {cz_esrgan.ESRGAN_DIR}.")

    # Mode batch
    if source_folder and os.path.isdir(source_folder):
        paths = _list_folder_images(source_folder)
        if not paths:
            raise gr.Error(f"No image in {source_folder}")
        last_result = last_source = None
        lines = [f"### Batch: {len(paths)} image(s) from `{source_folder}`"]
        t_batch = time.time()
        for p in paths:
            try:
                src = Image.open(p)
                result, t = process_one(src, esrgan_model, factor, denoise, steps,
                                        prompt, seed, tile, overlap,
                                        refine_tile=refine_tile, refine_overlap=refine_overlap,
                                        do_esrgan=do_esrgan, refine_first=refine_first,
                                        apply_force_ratio=True)
                _srcbase = os.path.splitext(os.path.basename(p))[0]
                _tag = f"{_srcbase}_" + ("upscaled" if do_esrgan else "img2img")
                dst = build_output_path(p, save_mode, output_dir, output_format,
                                        tag=_tag, seed=seed, size=result.size)
                if dst:
                    save_image(result, dst, output_format, meta=_gen_meta(
                        "upscale" if do_esrgan else "img2img", prompt, seed=seed,
                        steps=steps, guidance=cz_pipeline.GUIDANCE, size=result.size,
                        styles=styles,
                        extra={"source": os.path.basename(p), "factor": factor,
                               "denoise": denoise, "esrgan": esrgan_model if do_esrgan else None}))
                    if print_output:
                        print(os.path.abspath(dst))
                _LAST_RUN_DST = dst
                _append_time_log(time_log_path, p, dst, t, save_mode, output_format)
                lines.append(f"- `{os.path.basename(p)}` {result.size[0]}x{result.size[1]} "
                             f"esrgan {t['esrgan']:.1f}s + refine {t['refine']:.1f}s"
                             + (f" -> `{dst}`" if dst else " (display)"))
                last_result, last_source = result, src.convert("RGB")
            except Exception as e:
                lines.append(f"- `{os.path.basename(p)}` FAILED: {e}")
        lines.append(f"**Batch total: {time.time()-t_batch:.1f}s**")
        return last_result, last_source, "  \n".join(lines)

    # Mode image unique
    if image is None:
        raise gr.Error("Load an image (or specify a source folder for batch mode).")
    if isinstance(image, str):
        source_path = image
        src_img = Image.open(source_path)
    else:
        source_path = None
        src_img = image

    result, t = process_one(src_img, esrgan_model, factor, denoise, steps,
                            prompt, seed, tile, overlap,
                            refine_tile=refine_tile, refine_overlap=refine_overlap,
                            do_esrgan=do_esrgan, refine_first=refine_first,
                            apply_force_ratio=True)
    dst = None
    _srcbase = os.path.splitext(os.path.basename(source_path))[0] if source_path else None
    _tag = (f"{_srcbase}_" if _srcbase else "") + ("upscaled" if do_esrgan else "img2img")
    try:
        dst = build_output_path(source_path, save_mode, output_dir, output_format,
                                tag=_tag, seed=seed, size=result.size)
    except ValueError as e:
        dst = None
        save_warning = f"  \n[WARN] {e}"
    else:
        save_warning = ""
    if dst:
        save_image(result, dst, output_format, meta=_gen_meta(
            "upscale" if do_esrgan else "img2img", prompt, seed=seed, steps=steps,
            guidance=cz_pipeline.GUIDANCE, size=result.size, styles=styles,
            extra={"factor": factor, "denoise": denoise,
                   "esrgan": esrgan_model if do_esrgan else None}))
        if print_output:
            print(os.path.abspath(dst))
    _LAST_RUN_DST = dst
    _append_time_log(time_log_path, source_path, dst, t, save_mode, output_format)
    report = _format_timings(t, src_path=source_path, dst_path=dst) + save_warning
    return result, src_img.convert("RGB"), report


def _append_time_log(path, src, dst, t, save_mode, output_format):
    if not path:
        return
    try:
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        line = (f"{ts}\t{src or ''}\t{dst or ''}\t"
                f"esrgan={t.get('esrgan', 0):.2f}s\trefine={t.get('refine', 0):.2f}s\t"
                f"mode={save_mode}\tfmt={output_format}\n")
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        print(f"[WARN] time-log failed: {e}", file=sys.stderr)


# ----------------------------------------------------------------------------
# UI Gradio
# ----------------------------------------------------------------------------
def _refresh_models(new_dir):
    """Changes ESRGAN_DIR then returns an update for the Dropdown."""
    set_esrgan_dir(new_dir)
    models = list_esrgan_models()
    value = models[0] if models else None
    return gr.update(choices=models, value=value), f"{len(models)} model(s) found in {cz_esrgan.ESRGAN_DIR}"


# The official Z-Image base repos, offered directly in the "Z-Image checkpoint"
# dropdown (selecting one = a complete BASE_REPO swap).
ZIMAGE_BASE_REPOS = ["Tongyi-MAI/Z-Image-Turbo", "Tongyi-MAI/Z-Image"]
# The default Performance preset for each official base repo: Turbo (distilled,
# guidance 0) vs Base (needs a real CFG + more steps). The base repo's name
# ("...Z-Image") does not contain "base", so the mapping is explicit rather than done by
# substring. steps/guidance are then taken from the preset itself (a single source).
ZIMAGE_BASE_PERFORMANCE = {
    "Tongyi-MAI/Z-Image-Turbo": "Turbo (8 steps)",
    "Tongyi-MAI/Z-Image": "Base CFG (28 steps)",
}


def _ckpt_choices(names=None):
    """The checkpoint menu's choices in the Gradio [(label, value)] format: the label
    carries the format badge ('BF16 · 11.5 GB', 'GGUF Q6_K · 5.5 GB', 'FP8→bf16 · 5.7 GB
    (slow 1st load)'), the VALUE stays the raw file name -- presets, XYZ, the CLI and the
    prefs go on handling names, nothing else to adapt."""
    names = (ZIMAGE_BASE_REPOS + list_checkpoints()) if names is None else names
    out = []
    for n in names:
        badge = cz_pipeline.checkpoint_badge(n)      # '' for an HF repo
        out.append((f"{n}   [{badge}]" if badge else n, n))
    return out


def _refresh_checkpoints(new_dir, extra_dir=""):
    """Changes the checkpoints folder(s) (main + extra) + lists the merged models +
    persists."""
    set_checkpoints_dir(new_dir)
    set_checkpoints_extra_dir(extra_dir)
    try:
        _save_prefs_keys({"checkpoints_dir": cz_pipeline.CHECKPOINTS_DIR,
                          "checkpoints_extra_dir": cz_pipeline.CHECKPOINTS_EXTRA_DIR})
    except Exception:
        pass
    cks = list_checkpoints()
    n_new = _ensure_model_presets(cks)  # a basic preset for every new local model
    locs = " + ".join(d for d in (cz_pipeline.CHECKPOINTS_DIR, cz_pipeline.CHECKPOINTS_EXTRA_DIR) if d)
    msg = f"{len(cks)} checkpoint(s) in {locs} (saved)."
    if n_new:
        msg += f" +{n_new} preset(s) auto-created."
    # 3rd output: refreshes the Presets menu (new models -> new presets).
    return (gr.update(choices=_ckpt_choices(ZIMAGE_BASE_REPOS + cks)), msg,
            gr.update(choices=list_presets()))


def _performance_label_for(steps, guidance):
    """The name of the Performance preset matching (steps, guidance), otherwise None.
    Data-driven: respects the presets overridden through config.txt
    (performance_presets)."""
    for name, (s, gg) in PERFORMANCE.items():
        if int(s) == int(steps) and abs(float(gg) - float(guidance)) < 1e-3:
            return name
    return None


def _bounded_update(key, v):
    """gr.update for a bounded control, clamped (see _UI_BOUNDS / _clamp_ui).

    The steps/CFG writers are all driven by data from OUTSIDE the app -- config.txt's
    model_profiles and performance_presets, and the CivitAI community median, where a CFG
    of 7-12 is the norm. Out of range, the write itself succeeds and the NEXT Generate dies
    in gradio's preprocess, pointing at nothing.
"""
    return gr.update(value=_clamp_ui(key, v)[0])


def _perf_update(steps, guidance):
    """A gr.update for the Performance radio matching (steps, guidance), otherwise a no-op
    (leaves the current choice when no preset matches exactly)."""
    label = _performance_label_for(steps, guidance)
    return gr.update(value=label) if label else gr.update()


def _apply_checkpoint(name):
    """Selects either an official Z-Image base repo (a complete BASE_REPO swap), or a
    local single-file checkpoint (a transformer override, with the VAE/encoder from the base
    repo). Also adjusts steps/guidance AND the Performance preset according to the model's
    profile."""
    if not name:
        return (gr.update(), gr.update(), gr.update(), gr.update())
    # Another process holding VRAM makes the load spill into shared RAM (renders in
    # minutes/step, with no error) -> so it is said here, before the next run.
    busy = cz_pipeline.gpu_busy_warning()
    warn = f"\n\n⚠️ {busy}" if busy else ""
    if name in ZIMAGE_BASE_REPOS:
        # A complete base repo -> any single-file transformer is removed first, then
        # the base is swapped.
        set_zimage_transformer("")
        set_zimage_model(name)
        perf = ZIMAGE_BASE_PERFORMANCE.get(name)
        if perf and perf in PERFORMANCE:
            st, g = PERFORMANCE[perf]
            perf_upd = gr.update(value=perf)
        else:
            st, g = profile_for_model(name)
            perf_upd = _perf_update(st, g)
        return (f"Z-Image base: {name} -> {perf or 'auto'} (steps={st}, CFG={g}, "
                f"reload on next run).{warn}",
                _bounded_update("gen_steps", st), _bounded_update("guidance", g), perf_upd)
    path = resolve_checkpoint(name)
    set_zimage_transformer(path)
    st, g = profile_for_model(os.path.basename(path))
    badge = cz_pipeline.checkpoint_badge(name)
    return (f"Z-Image transformer: {os.path.basename(path)}"
            + (f" [{badge}]" if badge else "")
            + f" -> auto steps={st}, CFG={g} "
              f"(transformer swap on next run — VAE + text encoder stay loaded).{warn}",
            _bounded_update("gen_steps", st), _bounded_update("guidance", g), _perf_update(st, g))


# The Generate sliders' bounds, the single source for the sliders and for the CivitAI
# consensus guard: a sidecar written before the median ignored zeros (or a page whose
# images all publish "steps": 0) must never push a value the slider refuses.
GEN_STEPS_BOUNDS = _UI_BOUNDS["gen_steps"]
GUIDANCE_BOUNDS = _UI_BOUNDS["guidance"]


def _sane_reco(reco, what="CivitAI consensus"):
    """(steps or None, guidance or None) from a CivitAI 'recommended' dict, kept inside
    the sliders' bounds. A zero or negative value is treated as absent (it is CivitAI's
    "unknown"), a value above the slider's maximum is clamped; both are said in the log.
    Seen on 2026-11-07 (crispz-moss): a sidecar with steps 0 put the steps slider at 0
    (minimum 2) and Gradio refused every click after that ("Value 0 is less than minimum
    value 2"). The same code lives in the whole family, hence the same guard here."""
    reco = reco or {}
    st = g = None
    try:
        if reco.get("steps") is not None:
            st = int(reco["steps"])
    except (TypeError, ValueError):
        st = None
    try:
        if reco.get("guidance") is not None:
            g = float(reco["guidance"])
    except (TypeError, ValueError):
        g = None
    lo, hi = GEN_STEPS_BOUNDS
    if st is not None and st < lo:
        _log(f"{what}: steps {st} is not a usable value (slider minimum {lo}): ignored, "
             "the model profile applies")
        st = None
    elif st is not None and st > hi:
        _log(f"{what}: steps {st} clamped to the slider maximum {hi}")
        st = hi
    glo, ghi = GUIDANCE_BOUNDS
    if g is not None and g <= 0:
        _log(f"{what}: CFG {g} is not a usable value: ignored, the model profile applies")
        g = None
    elif g is not None and g > ghi:
        _log(f"{what}: CFG {g} clamped to the slider maximum {ghi}")
        g = ghi
    return st, g


def _ui_civitai_reco(name, progress=gr.Progress()):
    """Applies the CivitAI community settings to the current model (the consensus of the
    example images' 'meta': steps/CFG by median, the sampler by majority). Fetches the
    civitai.json sidecar when it is missing (with progress: hashing a 12 GB checkpoint
    with no cache can take several minutes on a HDD). Samplers with no Z-Image equivalent
    (DPM++...) are ignored: the current sampler is kept and only steps/CFG are applied."""
    import cz_civitai
    _noop = (gr.update(), gr.update(), gr.update(), gr.update())
    if not name or name in ZIMAGE_BASE_REPOS:
        return ("Pick a local checkpoint first (official base repos have no CivitAI page).",
                *_noop)
    try:
        path = resolve_checkpoint(name)
    except Exception as e:
        return (f"Checkpoint not found: {e}", *_noop)
    civ = cz_civitai.load_civitai_sidecar(path)
    reco = civ.get("recommended") or {}
    if not reco:
        def _prog(phase, frac, text):
            try:
                progress(frac if frac is not None else 0.5, desc=text or phase)
            except Exception:
                pass
        res = cz_civitai.fetch_civitai_for_model(path, progress=_prog)  # writes 'recommended'
        civ = cz_civitai.load_civitai_sidecar(path)
        reco = civ.get("recommended") or {}
        if not reco:
            return ("No community settings published on CivitAI for this model "
                    f"({res.get('message', '')}).", *_noop)
    samp, sched = cz_civitai.map_sampler_name(reco.get("sampler"))
    parts = []
    st_u = g_u = gr.update()
    r_st, r_g = _sane_reco(reco)
    if r_st is not None:
        st_u = gr.update(value=r_st)
        parts.append(f"steps={r_st}")
    elif reco.get("steps") is not None:
        parts.append(f"steps={reco['steps']} (not usable, ignored)")
    if r_g is not None:
        g_u = gr.update(value=r_g)
        parts.append(f"CFG={r_g}")
    elif reco.get("guidance") is not None:
        parts.append(f"CFG={reco['guidance']} (not usable, ignored)")
    if reco.get("sampler"):
        parts.append(f"sampler={reco['sampler']}"
                     + ("" if samp else " → no Z-Image equivalent, kept current"))
    if reco.get("size"):
        parts.append(f"size={reco['size']} (info only)")
    msg = (f"📊 CivitAI consensus ({reco.get('n', '?')} community image(s)): "
           + ", ".join(parts) if parts else "CivitAI page has no usable settings.")
    return (msg, st_u, g_u,
            gr.update(value=samp) if samp else gr.update(),
            gr.update(value=sched) if sched else gr.update())


def _apply_transformer_repo(repo):
    """Sets the transformer from an HF repo / diffusers folder OR a .safetensors.
    Adjusts steps/guidance AND the Performance preset according to the model's profile.
    An EMPTY field = a no-op: nothing is reset (otherwise this button would erase the
    checkpoint chosen just above). To go back to the pure base repo, pick an official repo
    in 'Z-Image checkpoint'."""
    repo = (repo or "").strip()
    if not repo:
        return ("Transformer override is empty — no change. Pick a model in 'Z-Image "
                "checkpoint' above (that also clears any override).",
                gr.update(), gr.update(), gr.update())
    set_zimage_transformer(repo)
    st, g = profile_for_model(repo)
    return (f"Transformer override: {repo} -> auto steps={st}, CFG={g} "
            f"(keeps base VAE/encoder loaded; transformer swap on next run).",
            _bounded_update("gen_steps", st), _bounded_update("guidance", g), _perf_update(st, g))


def _te_choices():
    """Choices of the 'Text encoder' dropdown: the default (the value ''), the folders
    found, and the current value when it comes from elsewhere (a pasted path, an HF repo)."""
    ch = [("Default (base repo's own)", "")]
    for p in cz_pipeline.list_text_encoders():
        ch.append((cz_pipeline._encoder_label(p), p))
    # ... and those from the Hugging Face cache that suit the base repo (the HF id as
    # the value).
    for label, hid in cz_pipeline.list_cached_text_encoders():
        if hid not in [v for _lab, v in ch]:
            ch.append((f"{label} (HF cache)", hid))
    cur = cz_pipeline.TEXT_ENCODER
    if cur and cur not in [v for _lab, v in ch]:
        ch.append((cz_pipeline._encoder_label(cur), cur))
    return ch


def _ui_set_text_encoder(src):
    """Applies and remembers the chosen encoder -- unless it does not suit the base repo:
    a named refusal, nothing changed, nothing written to the preferences."""
    src = (src or "").strip()
    try:
        why = cz_pipeline._text_encoder_problem(src) if src else None
    except Exception as e:           # an unreadable config: we refuse rather than crash
        why = f"it could not be checked ({type(e).__name__}: {e})"
    if why:
        return f"⚠️ Text encoder not applied: {why}."
    changed = src != cz_pipeline.TEXT_ENCODER
    cz_pipeline.set_text_encoder(src)
    _save_prefs_keys({cz_pipeline.CFG_TEXT_ENCODER_KEY: src})
    reload = " The model reloads on next run." if changed else ""
    if not src:
        return "Text encoder: the base repo's own." + reload
    return (f"Text encoder: **{cz_pipeline._encoder_label(src)}**. Tokenizer, VAE and "
            f"transformer stay the base repo's; Omni keeps its own encoder." + reload)


def _te_hint():
    """Why a downloaded encoder does not show up: it is of another size than the current
    base repo's. Without this line, the list reduced itself to "Default" without a word
    (caught on klein on 2026-09-10)."""
    try:
        other, width = cz_pipeline.cached_text_encoder_mismatches()
    except Exception:
        return ""
    if not other:
        return ""
    names = ", ".join(f"`{h}`" for h, _w in other[:3]) + (", ..." if len(other) > 3 else "")
    sizes = sorted({w for _h, w in other if w})
    return (f"ℹ️ {len(other)} text encoder(s) in the HF cache are hidden here: "
            f"{'/'.join(str(s) for s in sizes)} wide, and **{cz_pipeline.BASE_REPO}** needs "
            f"{width}. {names}. Pick a base of their size to use them.")


def _ui_refresh_text_encoders():
    return gr.update(choices=_te_choices()), _te_hint()


def _wild_sanitize(name):
    return "".join(c for c in (name or "").strip() if c.isalnum() or c in "_-")[:64]


def _ui_wild_refresh(new_dir):
    """Changes the folder + refreshes the dropdown of every wildcard + persists."""
    set_wildcards_dir(new_dir)
    try:
        _save_prefs_keys({"wildcards_dir": cz_prompt.WILDCARDS_DIR})
    except Exception:
        pass
    w = list_wildcards()
    return gr.update(choices=["None"] + w, value="None"), \
        f"{len(w)} wildcard file(s) in {cz_prompt.WILDCARDS_DIR} (saved)."


def _ui_wild_load(name):
    """Loads the selected wildcard's content into the editor."""
    if not name or name == "None":
        return "", ""
    p = os.path.join(cz_prompt.WILDCARDS_DIR, name + ".txt")
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        nlines = len([ln for ln in txt.splitlines() if ln.strip() and not ln.lstrip().startswith("#")])
        return txt, f"{name}: {nlines} option(s). Use __{name}__ in the prompt."
    except Exception as e:
        return "", f"Cannot read {name}: {e}"


def _ui_wild_insert(name, prompt_text):
    """Inserts __name__ at the end of the prompt."""
    if not name or name == "None":
        return gr.update(), "Pick a wildcard file first."
    tok = f"__{name}__"
    base = (prompt_text or "").rstrip()
    new = (base + (" " if base else "") + tok)
    return gr.update(value=new), f"Inserted {tok}."


def _ui_wild_save(name, content):
    """Saves the editor's content into the selected wildcard."""
    n = _wild_sanitize(name if name and name != "None" else "")
    if not n:
        return "Pick a wildcard file (or use Create new)."
    try:
        os.makedirs(cz_prompt.WILDCARDS_DIR, exist_ok=True)
        with open(os.path.join(cz_prompt.WILDCARDS_DIR, n + ".txt"), "w", encoding="utf-8") as f:
            f.write(content or "")
        return f"Saved {n}.txt."
    except Exception as e:
        return f"Save failed: {e}"


def _ui_wild_create(newname, content):
    """Creates a new wildcard + refreshes the dropdown."""
    n = _wild_sanitize(newname)
    if not n:
        return gr.update(), "Enter a valid name (letters/digits/_/-).", newname
    try:
        os.makedirs(cz_prompt.WILDCARDS_DIR, exist_ok=True)
        with open(os.path.join(cz_prompt.WILDCARDS_DIR, n + ".txt"), "w", encoding="utf-8") as f:
            f.write(content or "")
        return gr.update(choices=["None"] + list_wildcards(), value=n), f"Created {n}.txt.", ""
    except Exception as e:
        return gr.update(), f"Create failed: {e}", newname


# The number of LoRA slots displayed (configurable through the 'lora_slots' config, 1..10, default 3).
MAX_LORA_SLOTS = 10
LORA_SLOTS = max(1, min(MAX_LORA_SLOTS, int(_prefs.get("lora_slots", CONFIG.get("lora_slots", 3)))))


def _ui_set_lora_slots(n):
    """Sets the number of VISIBLE LoRA slots (Advanced) + persists (preferences.json).
    The slots beyond it stay present but hidden (a 'None' value -> ignored)."""
    n = max(1, min(MAX_LORA_SLOTS, int(n)))
    try:
        _save_prefs_keys({"lora_slots": n})
    except Exception:
        pass
    return [gr.update(visible=(i < n)) for i in range(MAX_LORA_SLOTS)]


def _refresh_loras(new_dir, extra_dirs=""):
    """Changes the loras folder (+ the 'a;b' extras) + refreshes ALL the slots (N is
    configurable) + persists."""
    set_loras_dir(new_dir)
    cz_pipeline.set_loras_extra_dirs(extra_dirs)
    try:
        _save_prefs_keys({"loras_dir": cz_pipeline.LORAS_DIR,    # persists -> survives a reboot
                          "loras_extra_dirs": list(cz_pipeline.LORAS_EXTRA_DIRS)})
    except Exception:
        pass
    lr = ["None"] + list_loras()
    locs = " + ".join(cz_pipeline._lora_dirs())
    status = f"{len(lr) - 1} LoRA(s) in {locs} (saved)."
    return tuple(gr.update(choices=lr) for _ in range(MAX_LORA_SLOTS)) + (status,)


def _apply_loras(*vals):
    """Applies the combination of the LoRA slots. vals = (name1, weight1, name2, weight2,
    ...)."""
    pairs = [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
    set_loras(pairs)
    if not cz_pipeline.LORAS:
        return "LoRA: none."
    return ("LoRA: " + ", ".join(f"{os.path.basename(p)}@{w}" for p, w in cz_pipeline.LORAS)
            + " (applied on next run — no model reload).")


def _path_for_lora(name):
    if not name or name in ("None", "none", ""):
        return None
    return cz_pipeline.resolve_lora_path(name)


def _lora_keywords_for(names):
    """Aggregates the keywords (trigger words) of the selected LoRAs."""
    kws = []
    for n in names:
        p = _path_for_lora(n)
        if p:
            k = lora_keywords(p)
            if k:
                kws.append(k)
    return ", ".join(kws)


def _ui_loras_apply(*vals):
    """Applies the slots (N) + aggregates the keywords of the selected LoRAs."""
    status = _apply_loras(*vals)
    return status, _lora_keywords_for(vals[0::2])


def _ui_loras_keywords(*names):
    """Fetches the keywords of every selected LoRA (a button)."""
    merged = _lora_keywords_for(names)
    return merged, (f"{len(merged.split(','))} keyword(s)." if merged
                    else "No keywords in the selected LoRA(s).")


def _ui_kw_to_prompt(prompt_text, keywords):
    """Appends the keywords to the end of the current prompt."""
    kw = (keywords or "").strip().strip(",").strip()
    if not kw:
        return gr.update()
    base = (prompt_text or "").strip()
    if base and not base.endswith(","):
        base += ", "
    return gr.update(value=base + kw)


# ----- LoRAs called in the prompt (<lora:name[:weight]>) + a CivitAI search -----
# The last names not found (the last run): pre-fills the CivitAI search of the 'Search
# CivitAI' panel (the Models > LoRA tab) — the Generate handler cannot write directly
# into that field (the Gradio outputs are frozen), so it goes through this module relay.
_LAST_MISSING_LORAS = []


def _consume_prompt_loras_ui(prompt_text):
    """The UI wrapper of cz_pipeline.consume_prompt_loras: extracts/resolves/activates the
    <lora:...> tags and remembers the names not found, for the CivitAI search."""
    global _LAST_MISSING_LORAS
    clean, missing = consume_prompt_loras(prompt_text)
    if missing:
        _LAST_MISSING_LORAS = list(missing)
    return clean, missing


def _missing_lora_report(missing):
    """A clean failure message when a <lora:...> of the prompt is not found locally: what,
    where to look on the disk, and how to download it from CivitAI."""
    names = ", ".join(f"`{n}`" for n in missing)
    return (f"⚠ **LoRA not found locally:** {names}.  \n"
            f"Nothing was generated (folder: `{cz_pipeline.LORAS_DIR}`). Fix the name in "
            f"the `<lora:...>` tag, drop the file into the LoRA folder, or open "
            f"**Models > \U0001F9E9 LoRA > \U0001F50E Search CivitAI**: the missing name is "
            f"pre-filled — Search, pick a candidate (Z-Image base first) and Download.")


# ----- A CivitAI search (Models > LoRA), to download a LoRA by name -----
# CivitAI does NOT spell the base model the way this app names it: the LoRAs that load here
# come back labelled 'ZImageTurbo', 'ZImageBase', 'Z-Image'. Those labels are read from the API and from the
# sidecars of a real LoRA folder, not guessed -- and that is why the comparison below is a
# normalised PREFIX. An equality match against the app's own name for the base finds
# NOTHING, which is what the "only" filter used to do in crispz-studio: ticked by default,
# it silently emptied every search.
_CIV_FAMILY = "ZImage"           # what loads here
_CIV_PREFERRED = ""          # ranked first inside the family ("" = no sub-tier)
_CIV_FILTER_LABEL = "Z-Image only"


def _civitai_base_prefixes():
    """(the family prefix, the preferred sub-base), normalised, for ranking the candidates."""
    return (cz_civitai._norm_base(_CIV_FAMILY), cz_civitai._norm_base(_CIV_PREFERRED))


def _ui_civitai_lora_search(query, family_only):
    """Searches CivitAI for a LoRA by name. Returns (the field, the candidates, the state,
    the status): the state carries the candidate dicts (label -> candidate) for the Download
    button. The candidates of the preferred base come first, then the rest of the family,
    then the foreign bases -- which are shown, not hidden, because the base is in the label
    and a foreign one is sometimes what you were looking for.

    An empty field picks up the last name a prompt asked for and did not find
    (<lora:...>), which is the whole reason this panel is reachable from that failure."""
    q = (query or "").strip() or (_LAST_MISSING_LORAS[0] if _LAST_MISSING_LORAS else "")
    if not q:
        return (gr.update(), gr.update(choices=[], value=None), {},
                "Type a LoRA name to search (or use a `<lora:...>` tag in the prompt first).")
    cands = cz_civitai.search_loras(q, limit=10)
    fam, pref = _civitai_base_prefixes()

    def _rank(c):
        b = cz_civitai._norm_base(c.get("baseModel"))
        if pref and b.startswith(pref):
            return 0
        return 1 if b.startswith(fam) else 2

    cands.sort(key=_rank)                        # stable: CivitAI's own order is kept
    if family_only:
        cands = [c for c in cands
                 if cz_civitai._norm_base(c.get("baseModel")).startswith(fam)]
    if not cands:
        hint = (f" with a {_CIV_FAMILY} base — untick '{_CIV_FILTER_LABEL}' to see the "
                f"other bases (they will not load here)." if family_only else
                ". Check the spelling, or the model may not be on CivitAI.")
        return (gr.update(value=q), gr.update(choices=[], value=None), {},
                f"No CivitAI result for **{q}**{hint}")
    state, labels = {}, []
    for c in cands:
        size = f"{c['sizeKB'] / 1024:.0f} MB" if c.get("sizeKB") else "size ?"
        label = (f"{c['modelName']} — {c['versionName']} [{c['baseModel'] or 'base ?'}] "
                 f"— {size}"
                 + (f" — by {c['creator']}" if c.get("creator") else "")
                 + (" — NSFW" if c.get("nsfw") else ""))
        if label in state:                       # two versions with the same label
            label += f" (v{c['versionId']})"
        state[label] = c
        labels.append(label)
    note = ""
    if pref:
        n_pref = sum(1 for c in cands
                     if cz_civitai._norm_base(c.get("baseModel")).startswith(pref))
        note = (f" {n_pref} with a {_CIV_PREFERRED} base." if n_pref
                else f" None with a {_CIV_PREFERRED} base — check the base in brackets.")
    return (gr.update(value=q), gr.update(choices=labels, value=labels[0]), state,
            f"{len(labels)} candidate(s) for **{q}** — pick one, then Download.{note} "
            f"[Open on CivitAI]({cands[0]['url']})")


def _ui_civitai_lora_download(label, state, progress=gr.Progress()):
    """Downloads the chosen candidate into LORAS_DIR (a verified SHA256 + preview/triggers),
    then refreshes the choices of ALL the LoRA slots. A failure = a message, never a crash."""
    cand = (state or {}).get(label)
    if not cand:
        return tuple(gr.update() for _ in range(MAX_LORA_SLOTS)) \
            + ("Search first, then pick a candidate to download.",)

    def _prog(_phase, frac, text):
        progress(frac if frac is not None else 0.0, desc=text)

    res = cz_civitai.download_model_file(cand, cz_pipeline.LORAS_DIR, progress=_prog)
    if not res.get("success"):
        return tuple(gr.update() for _ in range(MAX_LORA_SLOTS)) \
            + ("❌ " + res.get("message", "download failed"),)
    rel = os.path.relpath(res["path"], cz_pipeline.LORAS_DIR).replace(os.sep, "/")
    msg = f"✅ {res['message']}  \nSelect **{rel}** in a LoRA slot."
    lr = ["None"] + list_loras()
    return tuple(gr.update(choices=lr) for _ in range(MAX_LORA_SLOTS)) + (msg,)


def _ui_check_omni():
    return check_omni_available()


def _save_hf_token(token):
    """The Models tab: sets + persists the HF token (preferences.json, gitignored). Clears
    the field afterwards (the token is never displayed again)."""
    token = (token or "").strip()
    if not token:
        return gr.update(), ("No change. Enter a token (it won't be shown), or it stays as-is."
                             if hf_token_is_set() else "Enter a Hugging Face token to save.")
    set_hf_token(token)
    return gr.update(value=""), ("✅ HF token saved (preferences.json, gitignored) and applied. "
                                 "Gated downloads (e.g. FLUX.1-Krea-dev) will now authenticate.")


def _save_civitai_key(token):
    """Advanced: sets + persists the CivitAI key (preferences.json). Used by 'Fetch from
    CivitAI' in the Asset Browser. Clears the field afterwards."""
    token = (token or "").strip()
    if not token:
        return gr.update(), ("✅ A CivitAI key is set." if cz_civitai.API_KEY
                             else "Enter a CivitAI API key to save.")
    cz_civitai.set_api_key(token)
    try:
        _save_prefs_keys({"civitai_api_key": token})
    except Exception:
        pass
    return gr.update(value=""), "✅ CivitAI key saved (preferences.json) and applied."


def _save_paths_to_prefs(esrgan_dir, checkpoints_dir=None, checkpoints_extra_dir=None,
                         loras_dir=None, wildcards_dir=None):
    """Persists the paths in preferences.json (local) -> loaded on the next boot.
    The current Z-Image base repo (chosen through the dropdown) is persisted as it is."""
    set_esrgan_dir(esrgan_dir)
    if checkpoints_dir:
        set_checkpoints_dir(checkpoints_dir)
    if checkpoints_extra_dir is not None:
        set_checkpoints_extra_dir(checkpoints_extra_dir)
    if loras_dir:
        set_loras_dir(loras_dir)
    if wildcards_dir:
        set_wildcards_dir(wildcards_dir)
    _save_prefs_keys({"esrgan_dir": cz_esrgan.ESRGAN_DIR, "zimage_model": cz_pipeline.BASE_REPO,
                      "checkpoints_dir": cz_pipeline.CHECKPOINTS_DIR,
                      "checkpoints_extra_dir": cz_pipeline.CHECKPOINTS_EXTRA_DIR,
                      "loras_dir": cz_pipeline.LORAS_DIR,
                      "loras_extra_dirs": list(cz_pipeline.LORAS_EXTRA_DIRS),
                      "wildcards_dir": cz_prompt.WILDCARDS_DIR})
    return (f"Saved to {PREFS_PATH}: esrgan_dir, zimage_model, checkpoints_dir, "
            f"checkpoints_extra_dir, loras_dir, wildcards_dir={cz_prompt.WILDCARDS_DIR}")


# Order of the components the presets dropdown updates (it must match the UI).
_PRESET_UI_ORDER = ("factor", "denoise", "steps", "tile", "overlap",
                    "refine_tile", "refine_overlap", "cpu_offload")


def _apply_preset(name):
    """UI: returns the control updates for the chosen preset (the _PRESET_UI_ORDER order).
    Custom, or a missing key = no change on that control."""
    p = PRESETS.get(name, {})
    return [gr.update(value=p[k]) if k in p else gr.update() for k in _PRESET_UI_ORDER]


def _set_aspect(name):
    """UI: applies an aspect ratio -> (width, height)."""
    w, h = ASPECT_RATIOS.get(name, (1024, 1024))
    return w, h


def _ui_set_force_ratio(mode, aspect_name):
    """UI: the forced ratio for Upscale/img2img. 'Off' -> the native ratio is preserved;
    'Crop to fit' -> a center crop to the chosen Aspect ratio;
    'Extend (outpaint)' -> extends the image to the ratio (generated bands, nothing lost).
    Sets the state in cz_pipeline."""
    m = str(mode or "Off").strip().lower()
    set_force_ratio("" if m.startswith("off") else aspect_name)
    cz_pipeline.set_force_ratio_mode("extend" if m.startswith("extend") else "crop")


def _ui_set_detailer_denoise(v):
    """Sets the face detailer's denoise. cz_detailer's setter returns a status --
    useful to the CLI, of no use here: the slider already shows the value, and its bounds
    (0.1-0.7) are the clamp's, so there is nothing to announce. Without this airlock,
    Gradio warns on EVERY slider move ("returned too many output values"), and that noise
    ends up hiding a real warning."""
    cz_detailer.set_denoise(v)


def _ui_set_hand_denoise(v):
    """The same for the hand detailer."""
    cz_detailer.set_hand_denoise(v)


def _set_performance(name):
    """UI: applique un preset Performance -> (gen_steps, guidance)."""
    steps, g = PERFORMANCE.get(name, (8, 0.0))
    return steps, g


# Negative Improve in the UI: hidden when the negative has no effect on the model.
IMPROVE_NEGATIVE_UI = True


def _caption_choices(vision_models):
    """Choices of the Caption model: local BLIP, then the Ollama vision models detected
    ("ollama:<name>"). The current choice stays in the list, even before the detection."""
    ch = ["blip-large", "blip-base"] + [OLLAMA_CAPTION_PREFIX + m for m in (vision_models or [])]
    cur = _current_caption_kind()
    if cur not in ch:
        ch.append(cur)
    return ch


def _remembered_vision_model():
    """The vision model chosen in the previous session (preferences.json), or None."""
    try:
        return cz_core._load_prefs_raw().get("ollama_model")
    except Exception:
        return None


def _ui_detect_improve_models(url):
    """Lists ALL the Ollama models for Improve (rewriting text does not require vision).
    Ollama unreachable -> an empty list (the status comes from _ui_detect_ollama)."""
    try:
        return gr.update(choices=list_text_models(base=url), value=None)
    except Exception:
        return gr.update(choices=[], value=None)


def _ui_detect_ollama(url):
    """Detects Ollama and lists ONLY the vision models (Describe, Vision Mix, Caption
    model). Also called when the page loads: the list stayed empty until Detect was clicked,
    and Describe silently went through BLIP. Picks the remembered model back up."""
    try:
        models = _ollama_vision_models(base=url)
    except Exception:
        return (gr.update(choices=[], value=None),
                "Ollama not reachable. Describe will use the caption model fallback. "
                "Improve needs Ollama.", gr.update(choices=_caption_choices([])))
    if not models:
        return (gr.update(choices=[], value=None),
                "Ollama OK but no VISION model. Pull one, e.g. `ollama pull llava` or `moondream`.",
                gr.update(choices=_caption_choices([])))
    keep = _remembered_vision_model()
    value = keep if keep in models else models[0]
    return (gr.update(choices=models, value=value), f"Ollama OK - {len(models)} vision model(s).",
            gr.update(choices=_caption_choices(models)))


def _ui_remember_vision_model(model):
    """Remembers the chosen vision model (preferences.json) for the next launch."""
    if model:
        try:
            _save_prefs_keys({"ollama_model": model})
        except Exception as e:
            _dbg(f"save ollama_model pref failed: {e}")


def _ui_set_describe_style(style, length):
    """Describe's style and length (Prompt AI): active immediately, remembered; returns
    the instruction sent to the model (a preview)."""
    s, n = set_describe_style(style, length)
    try:
        _save_prefs_keys({"describe_style": s, "describe_length": n})
    except Exception as e:
        _dbg(f"save describe style pref failed: {e}")
    return describe_instruction(s, n)


def _ui_describe(image, model, url):
    """Describes the image -> fills the prompt. Ollama when a model is chosen, otherwise
    local BLIP."""
    image = _editor_img(image)
    if image is None:
        return gr.update(), "Drop an image to describe first."
    if model:
        try:
            return (gr.update(value=_ollama_describe(image, model, base=url)),
                    f"Described via {model} ({cz_ollama.DESCRIBE_STYLE}).")
        except Exception as e:
            # Ollama off or the model missing: the Caption model's caption rather than
            # nothing.
            try:
                return (gr.update(value=_local_caption(image)),
                        f"Ollama describe failed ({e}); described via the caption model instead.")
            except Exception as e2:
                return gr.update(), f"Ollama describe failed: {e} (caption model failed too: {e2})"
    try:
        return gr.update(value=_local_caption(image)), "Described via local captioner (no Ollama model)."
    except Exception as e:
        return gr.update(), f"No Ollama model selected and local captioner failed: {e}"


def _ui_improve(prompt_text, model, url, directives=""):
    """Improve of the POSITIVE prompt through Ollama (prompt_improve). The model: the one
    chosen for Improve, otherwise ollama_improve.model, otherwise the first installed one.
    `directives`: free instructions for THIS call (never saved). A failure -> the text is
    left untouched and the status says why (no more silent fallback to local keywords)."""
    if not (prompt_text or "").strip():
        return gr.update(), "Type a prompt first."
    try:
        out, used = improve_prompt(prompt_text, "positive", model or None, url, directives)
    except OllamaError as e:
        return gr.update(), f"⚠ Improve failed: {e}"
    extra = " with your directives" if (directives or "").strip() else ""
    return gr.update(value=out), f"Improved via {used}{extra}."


def _ui_improve_negative(negative_text, model, url, directives=""):
    """Improve of the NEGATIVE prompt. An empty box: starts from the standard negative and
    has it extended; Ollama unreachable -> the standard negative is inserted as it is with a
    warning."""
    try:
        out, used, warn = improve_negative(negative_text, model or None, url, directives)
    except OllamaError as e:
        return gr.update(), f"⚠ Improve negative failed: {e}"
    if warn:
        return gr.update(value=out), f"⚠ Ollama unavailable: {warn}."
    extra = " with your directives" if (directives or "").strip() else ""
    return gr.update(value=out), f"Negative improved via {used}{extra}."


def _ui_toggle_panel(opened):
    """The ✎ button next to an Improve: unfolds / folds its directives panel."""
    return (not opened), gr.update(visible=not opened)


def _ui_set_caption_model(kind):
    """Changes the local captioner + persists the choice in preferences.json."""
    k = set_caption_model(kind)
    try:
        _save_prefs_keys({"caption_model": k})
    except Exception as e:
        _dbg(f"save caption_model pref failed: {e}")
    if k.startswith(OLLAMA_CAPTION_PREFIX):
        return (f"Caption model set to **{k}** (saved). BLIP takes over if Ollama fails. Prefer a "
                "small vision model: it runs right before the image model.")
    return f"Caption model set to **{k}** (saved; loads on next use)."


def _ui_compose(r1, r2, r3, r4, model, url, directives=None):
    """'Fake Omni': describes each reference image (vision) then merges them into ONE
    prompt through the LLM. Fills the prompt box. directives (the \u270e panel, one call,
    never saved) steer the merge, e.g. 'the person from image 1 wears the outfit from
    image 2'."""
    refs = [im for im in (_editor_img(r) for r in [r1, r2, r3, r4]) if im is not None]
    if not refs:
        return gr.update(), "Add at least one reference image."
    if not model:
        return gr.update(), "Select an Ollama vision model in Advanced > Prompt AI (Detect)."
    try:
        caps = [_ollama_describe(im, model, base=url, length="Medium") for im in refs]
    except Exception as e:
        return gr.update(), f"Describe failed: {e}"
    try:
        merged = _ollama_compose(caps, model, base=url, directives=directives)
    except Exception as e:
        return gr.update(), f"Compose failed: {e}"
    return gr.update(value=merged), f"Composed one prompt from {len(refs)} image(s) via {model}."


def _ui_remove_bg(image, history, save_mode, output_dir):
    """Remove background -> the result (a transparent PNG) into the gallery + the
    history."""
    image = _editor_img(image)
    if image is None:
        return [], "Drop an image first.", history, history
    try:
        res = _remove_bg(image)
    except Exception as e:
        return [], f"Remove BG failed: {e}", history, history
    if save_mode != "display":
        try:
            dst = build_output_path(None, save_mode, output_dir, "png", tag="nobg", size=res.size)
            if dst:
                save_image(res, dst, "png")
        except Exception as e:
            _dbg(f"save nobg failed: {e}")
    new_hist = ([res] + list(history or []))[:200]
    return [res], "Background removed (transparent PNG).", new_hist, new_hist


def _ui_edit(mode, editor_value, dirs, ratio, fit, auto_describe, harmonize, harmonize_denoise,
             prompt, negative, styles, guidance, offload_mode, steps, strength, seed, save_mode,
             output_dir, output_format, history, progress=gr.Progress(track_tqdm=True)):
    """The unified Inpaint / Outpaint / Reframe tab. The `mode` picks the operation; the
    image (the editor), the prompt, the `steps` (the model's) and `strength` are shared.
      - Brush       : inpaints the painted area (inpaint_run)
      - Expand sides: a directional L/R/T/B outpaint (outpaint_directions)
      - Reframe     : a crop to the ratio, ~1 MP, Contain/Cover (reframe)
    auto_describe (outpaint/reframe): describes the central image through local BLIP (no
    Ollama) to guide the filling of the edges coherently.
"""
    cz_pipeline._PROGRESS = lambda f, d: progress(f, desc=d)
    try:
        bg, mask = _editor_to_image_mask(editor_value)
        if bg is None:
            return [], "Load an image first.", history, history
        set_offload_mode(offload_mode)
        set_guidance(guidance)
        # The same rules as Generate: seed -1 resolved to a concrete value, {a|b|c}
        # variants + wildcards expanded (tied to that seed), THEN the <lora:...> tags read
        # on the expanded text (resolved + activated before any loading; not found
        # -> a clean failure + a pre-filled CivitAI search).
        seed = resolve_seed(seed)
        cz_pipeline._LAST_SEED = seed
        prompt, _ = expand_prompt_pair(prompt, "", seed, index=0)
        prompt, _missing_loras = _consume_prompt_loras_ui(prompt)
        if _missing_loras:
            gr.Warning("LoRA not found: " + ", ".join(_missing_loras)
                       + " — see Models > LoRA > Search CivitAI")
            return [], _missing_lora_report(_missing_loras), history, history
        m = str(mode).lower()
        eff_prompt = prompt or ""
        # Auto-describe (the local captioner, no Ollama): useful for
        # outpaint/reframe -> the model "sees" the subject in the centre and continues the
        # scene instead of inventing one. Implicit when the prompt is EMPTY; also forced
        # when the box is ticked (as a prefix).
        if not m.startswith("brush") and (auto_describe or not eff_prompt.strip()):
            try:
                progress(0.05, desc="Describing center (caption model; first use downloads it)...")
                cap = _local_caption(bg)
                eff_prompt = (cap + (", " + eff_prompt if eff_prompt.strip() else "")).strip()
                _log(f"auto-describe: {cap}")
            except Exception as e:
                _log(f"auto-describe failed (continuing without): {e}")
        full_prompt, _ = _apply_styles(eff_prompt, negative, styles)
        painted = mask is not None and mask.getbbox() is not None
        try:
            if m.startswith("reframe"):
                try:
                    rw, rh = [int(x) for x in str(ratio).split(":")]
                except Exception:
                    rw, rh = 16, 9
                fit_mode = "cover" if str(fit).lower().startswith("cover") else "contain"
                res = reframe(bg, rw, rh, fit_mode, full_prompt, steps, seed, strength=strength)
                tag, info = "reframe", f"Reframe {ratio} ({fit_mode})"
            elif m.startswith("expand"):
                d = [x.lower() for x in (dirs or [])]
                if not d:
                    return [], "Pick at least one side (or Center).", history, history
                res = outpaint_directions(bg, mask if painted else None, d,
                                          full_prompt, steps, seed, strength=strength)
                tag, info = "outpaint", f"Outpaint {'+'.join(d)}"
            else:  # Brush -> inpaint
                if not painted:
                    return [], "Paint the area to change (brush).", history, history
                res = inpaint_run(bg, mask, full_prompt, steps, strength, seed)
                tag, info = "inpaint", "Inpaint"
        except Exception as e:
            _log(f"{mode} error: {e}")
            return [], f"{mode} failed: {e}", history, history
        # Harmonize: a light img2img pass (a Z-Image refine, no ESRGAN) over the WHOLE
        # final image -> unifies grain/light/joins and erases the "added area" look. A low
        # denoise (~0.2) so as not to reinvent the subject.
        if harmonize and float(harmonize_denoise) > 0.001:
            try:
                progress(0.9, desc="Harmonizing (img2img refine)...")
                hd = float(harmonize_denoise)
                # img2img: the effective steps = base x denoise -> so the base is
                # raised to keep ~8 real steps even at a low denoise (otherwise 1-2 steps =
                # useless).
                h_steps = min(40, max(int(steps), int(round(8.0 / max(hd, 0.05)))))
                res, _ = process_one(res, None, 1.0, hd, h_steps, full_prompt, seed, 512, 64,
                                     refine_tile=0, refine_overlap=64, do_esrgan=False)
                info += " + harmonize"
            except Exception as e:
                _log(f"harmonize failed (keeping edit): {e}")
        dst = None
        if save_mode != "display":
            try:
                dst = build_output_path(None, save_mode, output_dir, output_format,
                                        tag=tag, seed=seed, size=res.size)
                if dst:
                    save_image(res, dst, output_format, meta=_gen_meta(
                        tag, full_prompt, seed=seed, steps=steps, guidance=cz_pipeline.GUIDANCE,
                        size=res.size, styles=styles))
            except Exception as e:
                dst = None
                _dbg(f"save {tag} failed: {e}")
        item = _dl_path(res, dst)   # a download with the real file name when it was saved
        new_hist = ([item] + list(history or []))[:200]
        return [item], f"{info} -> {res.size[0]}x{res.size[1]}", new_hist, new_hist
    finally:
        cz_pipeline._PROGRESS = None


def _ui_clear_history():
    """Empties the session history (the state + the gallery)."""
    return [], []


def _ui_load_outputs(output_dir):
    """Loads the output folder's images into the session history."""
    files = _list_output_files(output_dir, 200)
    return files, files


# ---- Galerie avancee (panneau dedie: meta, suppression, flou) ----
def _gallery_filtered(output_dir, sort="Newest", filt=""):
    files = _list_output_files(output_dir, 4000)
    if filt:
        f = filt.lower()
        files = [p for p in files if f in os.path.basename(p).lower()]
    if sort == "Oldest":
        files.sort(key=os.path.getmtime)
    elif sort == "Name":
        files.sort(key=lambda p: os.path.basename(p).lower())
    else:  # Newest
        files.sort(key=os.path.getmtime, reverse=True)
    return files[:300]


def _gallery_load(output_dir, sort="Newest", filt=""):
    files = _gallery_filtered(output_dir, sort, filt)
    return files, files, f"{len(files)} image(s)."


def _gallery_selected(paths, evt: gr.SelectData):
    """Shows the selected image's metadata + its path."""
    if not paths or evt is None or evt.index is None or evt.index >= len(paths):
        return "*No selection.*", ""
    path = paths[evt.index]
    info = [f"**File:** `{os.path.basename(path)}`"]
    meta = _read_image_meta(path)
    if meta.get("prompt"):
        info.append(f"**Prompt:** {meta['prompt']}")
    if meta.get("negative"):
        info.append(f"**Negative:** {meta['negative']}")
    line2 = []
    for k in ("mode", "seed", "steps", "guidance", "size"):
        if meta.get(k) is not None:
            line2.append(f"{k}={meta[k]}")
    if meta.get("model"):
        line2.append(f"model={os.path.basename(str(meta['model']))}")
    if meta.get("loras"):
        line2.append("loras=" + ",".join(meta["loras"]))
    if line2:
        info.append("**Params:** " + "  ".join(line2))
    if not meta:  # no sidecar -> minimal info (the real size)
        try:
            with Image.open(path) as im:
                info.append(f"**Size:** {im.size[0]}x{im.size[1]}")
        except Exception:
            pass
    try:
        st = os.stat(path)
        info.append(f"**Weight:** {st.st_size / 1024:.0f} KB  Â·  "
                    f"**Modified:** {datetime.datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M}")
    except Exception:
        pass
    info.append(f"**Path:** `{path}`")
    return "  \n".join(info), path


def _gallery_delete(path, output_dir, sort="Newest", filt=""):
    """Deletes the selected file (+ its sidecar) then reloads the gallery."""
    msg = "Nothing to delete."
    if path and os.path.isfile(path):
        try:
            os.remove(path)
            if os.path.isfile(path + ".json"):   # the sidecar goes too
                os.remove(path + ".json")
            msg = f"Deleted {os.path.basename(path)}."
        except Exception as e:
            msg = f"Delete failed: {e}"
    files = _gallery_filtered(output_dir, sort, filt)
    return files, files, msg, "*Select an image to see its info.*", ""


# ----------------------------------------------------------------------------
# Asset Browser (Fooocus2026-style): a static SPA dropped into the output folder,
# opened through a file= link, fed by a JSON manifest + thumbnails.
# The same options (enabled, generate_thumbnails, thumbnail_size/quality, blur).
# ----------------------------------------------------------------------------
# Asset Browser (SPA + reindex + thumbnails + delete) -> cz_assetbrowser.py.
from cz_assetbrowser import (_ab_get, _ab_resolve_dir, ab_reindex, ab_open_fast,  # noqa: E402,F401
                             ab_build_catalog, delete_asset, rebuild_thumbs,
                             register_output_dir)


# Static assets (the Asset Browser SPA, the interface JS, the CSS) -> cz_assets.py
from cz_assets import ASSET_BROWSER_HTML, CZ_JS, FOOOCUS_CSS  # noqa: E402


# A reference to the running Blocks (filled in by build_ui), to allow output folders
# chosen in the UI on the fly. Gradio freezes `allowed_paths` at launch, but re-reads
# `blocks.allowed_paths` on EVERY file request -> so the current folder can be added to it
# when the Asset Browser is opened (with no restart).
_DEMO = None


def _allow_runtime_path(output_dir):
    """Adds the resolved output folder to the running Blocks' `allowed_paths`, so that
    Gradio agrees to serve index.html / the thumbnails should it have been changed in the UI
    after launch. No effect when the Blocks is not launched yet."""
    try:
        d = os.path.abspath(_ab_resolve_dir(output_dir))
        register_output_dir(output_dir)   # ... and a legal target for delete_asset
        paths = getattr(_DEMO, "allowed_paths", None)
        if paths is not None and d not in paths:
            paths.append(d)
            _dbg(f"asset-browser: allowed runtime path {d}")
    except Exception as e:
        _dbg(f"allow runtime path failed: {e}")


def _ui_ab_reindex(output_dir, thumb_size, quality, blur, gen_thumbs):
    """The FORCE button: regenerates ALL the thumbnails (synchronously) + the link."""
    _allow_runtime_path(output_dir)
    try:
        n, idx, _ = ab_reindex(output_dir, thumb_size, quality, blur, gen_thumbs,
                               background_thumbs=False)
    except Exception as e:
        return "", f"Asset Browser reindex failed: {e}"
    url = "/gradio_api/file=" + os.path.abspath(idx).replace("\\", "/")
    link = (f'<a href="{url}" target="_blank" style="display:inline-block;padding:8px 14px;'
            f'background:#3b4356;color:#fff;border-radius:6px;text-decoration:none;">'
            f'\U0001F5BC️ Open Asset Browser ({n} images)</a>')
    return link, f"Rebuilt all thumbnails for {n} image(s)."


def _ui_gallery_open(output_dir):
    """INSTANT opening: writes index.html and opens the tab right away, then (re)indexes
    (the manifest + the thumbnails) in the background. The SPA loads the existing manifest
    immediately and refreshes itself once the new index is ready."""
    _allow_runtime_path(output_dir)
    try:
        idx = ab_open_fast(output_dir, _ab_get("thumbnail_size"), _ab_get("thumbnail_quality"),
                           bool(_ab_get("blur_thumbnails")), bool(_ab_get("generate_thumbnails")))
    except Exception as e:
        return f"Gallery open failed: {e}", ""
    # The LoRAs / Models catalogue (Asset Browser tabs), built in the background.
    try:
        threading.Thread(target=ab_build_catalog,
                         args=(output_dir, cz_pipeline._lora_dirs(), cz_pipeline._checkpoint_dirs()),
                         daemon=True).start()
    except Exception as e:
        _dbg(f"catalog build spawn failed: {e}")
    url = "/gradio_api/file=" + os.path.abspath(idx).replace("\\", "/")
    return "Opening Asset Browser in a new tab (indexing in background)...", url


def _asset_focus_url(kind, name):
    """Opens the Asset Browser straight on the 'loras' or 'models' tab, focused on
    'name' (a card = the preview + the trigger words + examples) when it is a local file.
    Used by the icons next to the LoRA / checkpoint dropdowns. Returns (status, url)."""
    import urllib.parse
    name = (name or "").strip()
    out_dir = DEFAULT_OUTPUT_DIR
    _allow_runtime_path(out_dir)
    try:
        idx = ab_open_fast(out_dir, _ab_get("thumbnail_size"), _ab_get("thumbnail_quality"),
                           bool(_ab_get("blur_thumbnails")), bool(_ab_get("generate_thumbnails")))
    except Exception as e:
        return f"Asset Browser open failed: {e}", ""
    # The catalogue is built SYNCHRONOUSLY here (it is fast: no hashing) so that the
    # target is present in loras.json/models.json by the time the SPA focuses on it.
    try:
        ab_build_catalog(out_dir, cz_pipeline._lora_dirs(), cz_pipeline._checkpoint_dirs())
    except Exception as e:
        _dbg(f"catalog build (focus) failed: {e}")
    focus = ""
    if kind == "loras":
        focus = name if name and name != "None" else ""            # list_loras -> a relative path
    else:  # models: the HF base repo = no local file -> no focus (the tab alone)
        if name and name not in ZIMAGE_BASE_REPOS:
            # the models catalogue is indexed by the path relative to its folder
            # ('ZIB/model.safetensors'), the same entry list_checkpoints shows.
            focus = cz_pipeline.checkpoint_relname(name)
    url = "/gradio_api/file=" + os.path.abspath(idx).replace("\\", "/") + "?src=" + kind
    if focus:
        url += "&focus=" + urllib.parse.quote(focus)
    tgt = f" → {focus}" if focus else ""
    return (f"Opening Asset Browser ({kind}{tgt})…", url)


# Registry of the running CivitAI jobs (the key = the .safetensors' absolute path).
# Each state: {phase, frac (0..1 or null), text, done, ok, message}. Written by the fetch
# thread, read by _api_job_progress (polled from the Asset Browser).
_BG_JOBS = {}
_BG_LOCK = threading.Lock()


def _bg_job_set(key, **fields):
    with _BG_LOCK:
        st = _BG_JOBS.get(key) or {}
        st.update(fields)
        _BG_JOBS[key] = st


def _ui_set_ab_cache(path):
    """Changes the thumbnail cache folder (persisted + immediate effect for WRITING;
    SERVING the thumbnails from a new path needs a restart: allowed_paths is frozen at
    launch)."""
    import cz_core
    path = (path or "").strip()
    cz_core._prefs["ab_cache_dir"] = path        # effet immediat (lu par _ab_get)
    try:
        _save_prefs_keys({"ab_cache_dir": path})
    except Exception as e:
        return f"Save failed: {e}"
    if path.lower() == "output":
        return ("✅ Thumbnails will live NEXT TO the images (<out>/_index/thumbs, relative "
                "URLs — no restart needed).")
    target = path or os.path.join(HERE, "cache")
    try:
        os.makedirs(target, exist_ok=True)
    except Exception as e:
        return f"Saved, but cannot create '{target}': {e}"
    return (f"✅ Thumbnail cache → `{target}` (saved). New thumbnails are written there "
            "now; **restart the app** so they can be served (allowed_paths is fixed at "
            "launch), then Rebuild ALL thumbnails.")


def _civitai_model_path(rel, kind):
    """Absolute path of an Asset Browser entry, from its path RELATIVE to its own folder.

    The catalogue lists the extra checkpoints folder too (_checkpoint_dirs). Joining that
    relative path to the MAIN folder alone answered "model file not found" for every
    checkpoint stored elsewhere. LoRAs have a single folder in this fork (no
    'loras_extra_dirs'), so for them the main folder IS the whole list."""
    rel = str(rel or "").strip()
    if not rel:
        return ""
    return (cz_pipeline.resolve_lora_path(rel) if kind == "loras"
            else cz_pipeline.resolve_checkpoint(rel))


def _api_civitai_fetch(rel, kind):
    """API (Asset Browser): starts a model's CivitAI enrichment IN THE BACKGROUND and
    returns the job's key immediately. The client then polls civitai_progress.
    A thread runs the fetch (preview + trigger words + examples), updates the state at every
    phase, then rebuilds the LoRAs/Models catalogue."""
    try:
        import cz_civitai
        path = _civitai_model_path(rel, kind)
        key = os.path.abspath(path)
        _bg_job_set(key, phase="start", frac=None, text="Starting…",
                         done=False, ok=False, message="")

        def _progress(phase, frac, text):
            _bg_job_set(key, phase=phase, frac=frac, text=text, done=False)

        def _work():
            try:
                res = cz_civitai.fetch_civitai_for_model(path, progress=_progress)
                try:
                    ab_build_catalog(DEFAULT_OUTPUT_DIR, cz_pipeline._lora_dirs(),
                                     cz_pipeline._checkpoint_dirs())
                except Exception as e:
                    _dbg(f"catalog rebuild after civitai fetch failed: {e}")
                _bg_job_set(key, phase="done", frac=1.0, done=True,
                                 ok=bool(res.get("success")),
                                 text=res.get("message", "done"),
                                 message=res.get("message", "done"))
            except Exception as e:
                _bg_job_set(key, phase="error", frac=None, done=True, ok=False,
                                 text=f"error: {e}", message=f"error: {e}")

        threading.Thread(target=_work, daemon=True).start()
        return key
    except Exception as e:
        return f"error: {e}"


def _api_thumbs_rebuild(kind):
    """API (Asset Browser, the 'Rebuild thumbnails' button): FORCE-regenerates every
    thumbnail of the current tab (outputs / loras / models), in parallel and in the
    background. Returns a job key to poll through job_progress."""
    try:
        kind = (kind or "").strip() or "outputs"
        key = "__thumbs__:" + kind
        _bg_job_set(key, phase="start", i=0, n=0, text="Scanning…",
                    done=False, ok=False, summary=None)

        def _progress(done, total, name):
            _bg_job_set(key, phase="thumbs", i=done, n=total, done=False,
                        text=f"{name}")

        def _work():
            try:
                _allow_runtime_path(DEFAULT_OUTPUT_DIR)
                res = rebuild_thumbs(kind, DEFAULT_OUTPUT_DIR,
                                     loras_dir=cz_pipeline._lora_dirs(),
                                     checkpoints_dir=cz_pipeline._checkpoint_dirs(),
                                     force=True, progress=_progress)
                _bg_job_set(key, phase="done", done=True, ok=True, summary=res,
                            text=(f"{res['made']} rebuilt, {res['failed']} failed "
                                  f"({res['total']} total)"))
            except Exception as e:
                _bg_job_set(key, phase="error", done=True, ok=False,
                            text=f"error: {e}", summary=None)

        threading.Thread(target=_work, daemon=True).start()
        return key
    except Exception as e:
        return f"error: {e}"


def _api_job_progress(key):
    """API (Asset Browser): the current state of a background job (JSON). done=true when
    it is over. Serves all 3 job types: a per-model CivitAI fetch, a batch, a thumbnail
    rebuild."""
    with _BG_LOCK:
        st = _BG_JOBS.get(key)
        st = dict(st) if st else {"phase": "unknown", "frac": None, "text": "",
                                  "done": True, "ok": False, "message": "no such job"}
    return json.dumps(st)


def _api_civitai_fetch_all(kind):
    """API (Asset Browser, the 'Fetch all missing' button): enriches IN THE BACKGROUND
    every missing model of the LoRAs or checkpoints folder (the same core as the .bat/.sh
    script cz_civitai_batch). Returns a batch job key to poll through civitai_progress."""
    try:
        import cz_civitai_batch
        import cz_civitai
        kind = (kind or "").strip() or "loras"
        key = "__batch__:" + kind
        _bg_job_set(key, phase="start", i=0, n=0, text="Starting…",
                         done=False, ok=False, summary=None)

        def _progress(i, n, name, phase, text):
            _bg_job_set(key, phase=phase, i=i, n=n, text=text, done=False)

        def _work():
            try:
                api_key = getattr(cz_civitai, "API_KEY", None)
                summary = cz_civitai_batch.run(
                    kind=kind, api_key=api_key, progress=_progress,
                    # the LIVE folders (changeable in the UI), the EXTRA checkpoints
                    # folder included: the catalogue shows it, so "fetch all missing" must
                    # cover it. One LoRA folder in this fork -> it is the whole list.
                    loras_dir=cz_pipeline._lora_dirs(),
                    checkpoints_dir=cz_pipeline._checkpoint_dirs())
                try:
                    ab_build_catalog(DEFAULT_OUTPUT_DIR, cz_pipeline._lora_dirs(),
                                     cz_pipeline._checkpoint_dirs())
                except Exception as e:
                    _dbg(f"catalog rebuild after batch failed: {e}")
                _bg_job_set(
                    key, phase="done", done=True, ok=True, summary=summary,
                    text=(f"enriched {summary['enriched']}, updated {summary['updated']}, "
                          f"skipped {summary['skipped']}, failed {summary['failed']}"))
            except Exception as e:
                _bg_job_set(key, phase="error", done=True, ok=False,
                                 text=f"error: {e}", summary=None)

        threading.Thread(target=_work, daemon=True).start()
        return key
    except Exception as e:
        return f"error: {e}"


# delete_asset -> cz_assetbrowser.py (imported at the top; exposed through api_name in build_ui).
# _pil_to_b64_jpeg -> cz_core.py (importe en tete).


def _make_compare_html(src_img, result_img):
    """A standalone before/after comparer: 2 stacked <img>, a range slider driving a
    clip-path."""
    if src_img is None or result_img is None:
        return "<div style='padding:1em;color:#888'>No result to compare.</div>"
    src_b64 = _pil_to_b64_jpeg(src_img)
    res_b64 = _pil_to_b64_jpeg(result_img)
    uid = uuid.uuid4().hex[:8]
    return f"""
<div style="position:relative; max-width:100%; user-select:none;">
  <img src="data:image/jpeg;base64,{src_b64}" style="display:block; width:100%; height:auto;" alt="source" />
  <img id="cmp-top-{uid}" src="data:image/jpeg;base64,{res_b64}"
       style="position:absolute; top:0; left:0; display:block; width:100%; height:100%;
              clip-path: inset(0 50% 0 0); -webkit-clip-path: inset(0 50% 0 0);" alt="resultat" />
  <div id="cmp-bar-{uid}" style="position:absolute; top:0; left:50%; width:2px; height:100%;
       background:#fff; box-shadow:0 0 4px rgba(0,0,0,0.5); pointer-events:none;"></div>
  <input type="range" min="0" max="100" value="50"
         oninput="
           var v=this.value;
           document.getElementById('cmp-top-{uid}').style.clipPath='inset(0 '+(100-v)+'% 0 0)';
           document.getElementById('cmp-top-{uid}').style.webkitClipPath='inset(0 '+(100-v)+'% 0 0)';
           document.getElementById('cmp-bar-{uid}').style.left=v+'%';
         "
         style="position:absolute; bottom:10px; left:5%; width:90%; height:14px; cursor:ew-resize;" />
  <div style="position:absolute; top:8px; left:8px; padding:2px 8px; background:rgba(0,0,0,0.6); color:#fff;
              font-size:12px; border-radius:4px; pointer-events:none;">BEFORE</div>
  <div style="position:absolute; top:8px; right:8px; padding:2px 8px; background:rgba(0,0,0,0.6); color:#fff;
              font-size:12px; border-radius:4px; pointer-events:none;">AFTER</div>
</div>
"""


def _ui_run(image, source_folder, esrgan_model, factor, denoise, steps, prompt, seed,
            tile, overlap, offload_mode, refine_tile, refine_overlap, do_esrgan, guidance,
            save_mode, output_dir, output_format):
    """The UI adapter: calls run() and returns (result_image, html_slider, report_markdown)."""
    set_offload_mode(offload_mode)
    set_guidance(guidance)
    last_result, last_source, report = run(
        image, source_folder, esrgan_model, factor, denoise, steps, prompt, seed,
        tile, overlap, save_mode=save_mode, output_dir=output_dir,
        output_format=output_format, refine_tile=refine_tile, refine_overlap=refine_overlap,
        do_esrgan=bool(do_esrgan),
    )
    html = _make_compare_html(last_source, last_result)
    return last_result, html, report


def _ui_txt2img(prompt, negative, width, height, gen_steps, seed, guidance, upscale,
                esrgan_model, factor, denoise, offload_mode):
    """The txt2img UI adapter: generates then (optionally) upscales. Returns (image, report)."""
    set_offload_mode(offload_mode)
    set_guidance(guidance)
    result, t = txt2img_run(prompt, width, height, gen_steps, seed, negative,
                            upscale=bool(upscale), esrgan_model=esrgan_model,
                            factor=factor, denoise=denoise, steps=DEFAULT_STEPS)
    rep = f"txt2img **{result.size[0]}x{result.size[1]}** in **{t['txt2img']:.1f}s**"
    if upscale:
        rep += (f"  \nESRGAN **{t['esrgan']:.1f}s** + refine **{t['refine']:.1f}s** "
                f"-> **{result.size[0]}x{result.size[1]}**")
    return result, rep


def _vram_hint(e):
    """The advice attached to the report when a render fails for lack of VRAM, after the
    cache has been emptied and cz_pipeline.retry_on_oom has tried again."""
    if not cz_pipeline.is_oom(e):
        return ""
    return ("  \n**VRAM full**, even after clearing the cache: close the other GPU apps "
            "(ComfyUI...), lower Image number, the upscale factor or the number of "
            "references. If the next render fails too, restart crispz-studio.")


def _with_live_preview(fn):
    """Makes a Generate handler show the image AS IT FORMS, in the result gallery.

    The denoise drops a small projection of its latents into cz_pipeline at every step
    (preview_snapshot). This wrapper turns the handler into a generator: it runs `fn` in
    a thread and, while that thread works, hands each new frame to the gallery -- the
    three other outputs left alone. The finished images then replace the last frame.

    ONE component, ONE event writing it. An earlier design streamed the preview into a
    second component from a SECOND event on the same button, because two concurrent
    events writing the same output race and the loser could be the finished image. That
    race cannot happen here: the frames and the result come out of the same generator,
    in order.

    `fn` keeps its fifteen exits untouched -- avoiding that rewrite is the whole point of
    wrapping. The price is the worker thread: gradio's progress bar lives in context
    variables bound to the calling thread, so the context is COPIED into it. Without that
    copy, progress() there does nothing at all, silently.

    With the live preview turned off in the config, the old direct call is used: no
    thread, no generator behaviour change to inherit.
"""
    @functools.wraps(fn)
    def _wrapped(*a, **kw):
        if not cz_pipeline.LIVE_PREVIEW_ENABLED:
            cz_pipeline.preview_begin()
            try:
                yield fn(*a, **kw)
            finally:
                cz_pipeline.preview_end()
            return
        box = {}

        def _run():
            try:
                box["out"] = fn(*a, **kw)
            except BaseException as exc:        # noqa: BLE001 - re-raised as is
                box["err"] = exc

        cz_pipeline.preview_begin()
        worker = threading.Thread(target=contextvars.copy_context().run, args=(_run,),
                                  name="cz-generate", daemon=True)
        worker.start()
        try:
            last, n = -1, 0
            while worker.is_alive():
                p = cz_pipeline.preview_snapshot()
                if p["img"] is not None and p["seq"] != last:
                    last, n = p["seq"], n + 1
                    yield [p["img"]], gr.update(), gr.update(), gr.update()
                worker.join(_LIVE_PREVIEW_POLL)   # wakes as soon as the render is done
        finally:
            worker.join()
            cz_pipeline.preview_end()
        _dbg(f"live preview: {n} frame(s) shown")
        if "err" in box:
            raise box["err"]
        yield box["out"]
    return _wrapped


def _ui_generate(prompt, negative, styles, style_random, use_input, input_image,
                 input_mode, ref1, ref2, ref3, ref4, faceswap_enable, faceswap_src,
                 width, height, gen_steps, image_number, seed, guidance, offload_mode,
                 esrgan_model, do_esrgan, do_refine, refine_first, factor, denoise, refine_steps,
                 tile, overlap, refine_tile, refine_overlap,
                 save_mode, output_dir, output_format, history,
                 auto_upscale=False,
                 progress=gr.Progress(track_tqdm=True)):
    """The unified Fooocus-style Generate button. Returns 4 outputs:
    (the run's images, the report, history_state, history_gallery). The history accumulates
    the session's renders (most recent first, capped at 200)."""
    cz_pipeline._STOP = False
    cz_pipeline._PROGRESS = lambda f, d: progress(f, desc=d)
    progress(0.0, desc="Starting...")
    # The image inputs are gr.ImageEditor (crop) -> extract the cropped PIL.
    input_image = _editor_img(input_image)
    faceswap_src = _editor_img(faceswap_src)
    ref1, ref2, ref3, ref4 = (_editor_img(ref1), _editor_img(ref2),
                              _editor_img(ref3), _editor_img(ref4))

    def _done(imgs, rep, paths=None):
        # FaceSwap post-processing (optional, gated). It applies to every mode.
        if faceswap_enable and faceswap_src is not None and imgs:
            try:
                imgs = [_faceswap(im, faceswap_src) for im in imgs]
                rep += " + faceswap"
                paths = [None] * len(imgs)   # new images -> new paths
                if save_mode != "display":
                    for k, im in enumerate(imgs):
                        dst = build_output_path(None, save_mode, output_dir, output_format,
                                                tag="faceswap", seed=seed, size=im.size,
                                                index=(k + 1 if len(imgs) > 1 else 0))
                        if dst:
                            save_image(im, dst, output_format)
                            paths[k] = dst
            except Exception as e:
                _log(f"faceswap error: {e}")
                rep += f"  \n[faceswap skipped: {e}]"
        # Gallery + history: the file's path (the real name at download time) when
        # available, otherwise the PIL image (a preview). _dl_path keeps the preview intact
        # either way.
        paths = paths or [None] * len(imgs)
        gallery = [_dl_path(imgs[i], paths[i] if i < len(paths) else None) for i in range(len(imgs))]
        new_hist = (list(gallery) + list(history or []))[:200]
        return gallery, rep, new_hist, new_hist

    try:
        set_offload_mode(offload_mode)
        set_guidance(guidance)
        # seed -1 resolved to a CONCRETE value for EVERY branch (Omni included):
        # reproducible, remembered (the "Reuse last seed" button), written into the
        # metadata, and needed by the {a|b|c} variants / wildcards tied to the seed.
        base_seed = resolve_seed(seed)
        cz_pipeline._LAST_SEED = base_seed

        def _prep(s, i):
            """The prompt of ONE image (seed s, index i in the batch): {a|b|c} variants +
            wildcards of the positive and the negative, THEN the <lora:name[:weight]> tags
            read on the EXPANDED text (a LoRA placed in an option that was not drawn is
            never activated; activation per image, a hot-swap only when the set changes),
            THEN styles. Returns (prompt, negative, the chosen styles, the LoRAs not found)."""
            p_i, n_i = expand_prompt_pair(prompt, negative, s, index=i)
            p_i, missing = _consume_prompt_loras_ui(p_i)
            n_i = strip_lora_tags(n_i)   # a fragment of syntax never goes to the encoder
            chosen = _pick_styles(styles, style_random)
            fp_i, fn_i = _apply_styles(p_i, n_i, chosen)
            return fp_i, fn_i, chosen, missing

        def _lora_stop(missing, imgs=(), reps=(), paths=None):
            # A LoRA not found -> a clean failure (a message + a pre-filled CivitAI
            # search): we do not generate without the LoRA that was asked for; the images
            # already made stay.
            gr.Warning("LoRA not found: " + ", ".join(missing)
                       + " — see Models > LoRA > Search CivitAI")
            return _done(list(imgs), "  \n".join(list(reps) + [_missing_lora_report(missing)]),
                         paths)

        mode = "img2img/upscale" if (use_input and input_image is not None) else "txt2img"
        _log(f"Generate ({mode})")
        _dbg(f"params: mode={mode} use_input={use_input} has_img={input_image is not None} "
             f"size={int(width)}x{int(height)} gen_steps={int(gen_steps)} n={int(image_number)} "
             f"seed={base_seed} guidance={float(guidance)} offload={offload_mode} styles={styles}")
        _dbg(f"prompt='{(prompt or '')[:160]}' | negative='{(negative or '')[:80]}'")
        # --- Omni multi-reference (a composition from several images) ---
        # A guard rail: Omni is only routed to when an Omni model is configured. Otherwise
        # (a stale UI in the browser, the mode left on Omni) we fall back to
        # txt2img/img2img instead of failing.
        omni_ready = bool((cz_pipeline.OMNI_MODEL or "").strip())
        if use_input and input_mode == "Reference (Omni)" and omni_ready:
            refs = [r for r in [ref1, ref2, ref3, ref4] if r is not None]
            _dbg(f"omni: {len(refs)} ref(s), size={int(width)}x{int(height)}")
            if not refs:
                return _done([], "Omni: add at least one reference image.")
            # As in txt2img: an "Image number" batch (each image replays the
            # composition with seed+i, and the variants, wildcards and random style are
            # drawn again per image), then upscale and the detailer. Omni only made one
            # image and ignored those three settings without a word.
            n = max(1, int(image_number))
            images, img_paths, notes, total_t, upscaled = [], [], [], 0.0, False
            for i in range(n):
                if cz_pipeline._STOP:
                    _log(f"stop requested after {i}/{n} image(s)")
                    break
                s = base_seed if cz_pipeline._NO_SEED_INCREMENT else base_seed + i
                progress(i / n, desc=f"Image {i + 1}/{n}")
                full_prompt, full_negative, picked_styles, _missing = _prep(s, i)
                if _missing:
                    return _lora_stop(_missing, images, notes, img_paths)
                if style_random:
                    _log(f"random style #{i + 1}: {picked_styles}")
                t0 = time.time()
                try:
                    img = cz_pipeline.retry_on_oom("omni", generate_omni, refs, full_prompt,
                                                   full_negative, width, height, gen_steps, s)
                except Exception as e:
                    _log(f"omni error: {e}")
                    # The images already produced stay displayed and saved.
                    return _done(images, "  \n".join(notes + [f"Omni error: {e}{_vram_hint(e)}"]),
                                 img_paths)
                total_t += time.time() - t0
                tag, gmode = "omni", "omni"
                if auto_upscale:
                    # The same chaining as in txt2img: Upscale (ESRGAN + refine), with
                    # no manual action.
                    progress((i + 0.5) / n, desc=f"Upscaling {i + 1}/{n}")
                    base_img = img
                    eff_denoise = float(denoise) if do_refine else 0.0
                    try:
                        img, ut = cz_pipeline.retry_on_oom(
                            "upscale", process_one,
                            base_img, esrgan_model, factor, eff_denoise, refine_steps,
                            full_prompt, s, tile, overlap, refine_tile=refine_tile,
                            refine_overlap=refine_overlap, do_esrgan=bool(do_esrgan),
                            refine_first=bool(refine_first))
                    except Exception as e:
                        # The Omni image is already made: we keep it and say why.
                        _log(f"omni upscale error: {e}")
                        img = base_img
                        notes.append(f"[image {i + 1}: upscale skipped: {e}]")
                    else:
                        total_t += ut.get("esrgan", 0.0) + ut.get("refine", 0.0)
                        tag, gmode, upscaled = "omni_upscaled", "omni+upscale", True
                        # Option: ALSO save the original Omni image (before the
                        # upscale).
                        if cz_pipeline._SAVE_PRE_UPSCALE and save_mode != "display":
                            try:
                                pre_dst = build_output_path(
                                    None, save_mode, output_dir, output_format, tag="omni",
                                    seed=s, size=base_img.size, index=(i + 1 if n > 1 else 0))
                                if pre_dst:
                                    save_image(base_img, pre_dst, output_format, meta=_gen_meta(
                                        "omni", full_prompt, full_negative, s, gen_steps,
                                        cz_pipeline.GUIDANCE, base_img.size,
                                        styles=picked_styles, extra={"refs": len(refs)}))
                                    _dbg(f"saved pre-upscale: {pre_dst}")
                            except Exception as e:
                                _dbg(f"pre-upscale save failed: {e}")
                # The auto detailer (faces, hands) on the FINAL image (after the upscale, if any).
                if cz_detailer.DETAILER_ENABLED:
                    progress((i + 0.85) / n, desc=f"Detailing faces {i + 1}/{n}")
                    try:
                        img, _nf = cz_detailer.detail_faces(
                            img, full_prompt, s, steps=int(refine_steps),
                            progress=lambda t: progress((i + 0.9) / n, desc=t))
                    except Exception as e:
                        _log(f"detailer failed: {e}")
                if cz_detailer.HAND_ENABLED:
                    progress((i + 0.92) / n, desc=f"Detailing hands {i + 1}/{n}")
                    try:
                        img, _nh = cz_detailer.detail_hands(
                            img, full_prompt, s, steps=int(refine_steps),
                            progress=lambda t: progress((i + 0.95) / n, desc=t))
                    except Exception as e:
                        _log(f"hand detailer failed: {e}")
                images.append(img)
                omni_dst = None
                if save_mode != "display":
                    try:
                        omni_dst = build_output_path(None, save_mode, output_dir, output_format,
                                                     tag=tag, seed=s, size=img.size,
                                                     index=(i + 1 if n > 1 else 0))
                        if omni_dst:
                            save_image(img, omni_dst, output_format, meta=_gen_meta(
                                gmode, full_prompt, full_negative, s, gen_steps,
                                cz_pipeline.GUIDANCE, img.size, styles=picked_styles,
                                extra={"refs": len(refs)}))
                            _dbg(f"saved: {omni_dst}")
                    except Exception as e:
                        omni_dst = None
                        _dbg(f"save failed: {e}")
                img_paths.append(omni_dst)
                # Between two images, torch's cache goes back to the driver (the kernels
                # loaded on demand have no access to it): on crispz-klein, it was on the 4th
                # image of an Omni + upscale + detailer batch that the card was full.
                cz_pipeline.release_vram()
            progress(1.0, desc="Done")
            if not images:
                return _done([], "Stopped before any image.")
            suffix = " (stopped)" if cz_pipeline._STOP else ""
            rep = (f"{'omni+upscale' if upscaled else 'omni'} x{len(images)} - "
                   f"**{images[0].size[0]}x{images[0].size[1]}** in **{total_t:.1f}s** "
                   f"from {len(refs)} ref(s){suffix}")
            return _done(images, "  \n".join([rep] + notes), img_paths)
        if use_input and input_image is not None:
            # Refine (img2img) decoche -> denoise 0 = saute la passe de diffusion (lente).
            eff_denoise = float(denoise) if do_refine else 0.0
            # An "Image number" batch, as in txt2img: each image replays the refine
            # with seed+i (wildcards + the random style drawn again per image). Without a
            # refine (denoise 0) the output is deterministic -> n identical images: so it is
            # clamped to 1.
            n = max(1, int(image_number))
            if eff_denoise <= 0.0 and n > 1:
                _log(f"img2img: no refine (denoise 0) -> deterministic output, batch {n} -> 1")
                n = 1
            _dbg(f"img2img: esrgan={esrgan_model} do_esrgan={do_esrgan} do_refine={do_refine} "
                 f"n={n} seed={base_seed} factor={factor} denoise={eff_denoise} "
                 f"refine_steps={int(refine_steps)} tile={int(tile)} "
                 f"refine_tile={int(refine_tile)} model={cz_pipeline.BASE_REPO} transformer={cz_pipeline.ZIMAGE_TRANSFORMER}")
            images, img_paths, reports = [], [], []
            for i in range(n):
                if cz_pipeline._STOP:
                    _log(f"stop requested after {i}/{n} image(s)")
                    break
                s = base_seed if cz_pipeline._NO_SEED_INCREMENT else base_seed + i
                progress(i / n, desc=f"Image {i + 1}/{n}")
                fp, _fn, chosen, _missing = _prep(s, i)
                if _missing:
                    return _lora_stop(_missing, images, reports, img_paths)
                if style_random:
                    _log(f"random style #{i + 1}: {chosen}")
                try:
                    last_result, last_source, report = run(
                        input_image, None, esrgan_model, factor, eff_denoise, refine_steps, fp, s,
                        tile, overlap, save_mode=save_mode, output_dir=output_dir,
                        output_format=output_format, refine_tile=refine_tile, refine_overlap=refine_overlap,
                        do_esrgan=bool(do_esrgan), refine_first=bool(refine_first), styles=chosen)
                except Exception as e:
                    _log(f"img2img/upscale error: {e}")
                    msg = f"Upscale/img2img failed: {e}"
                    if "CUDA" in str(e) or "out of memory" in str(e).lower():
                        msg += ("  \n**VRAM full** (another GPU app like ComfyUI still loaded? "
                                "spill -> Windows TDR timeout). Close the other GPU apps, **restart "
                                "crispz-studio** (the CUDA context is dead), lower refine_tile / factor.")
                    # The images already produced stay displayed/saved.
                    return _done(images, "  \n".join(reports + [msg]), img_paths)
                images.append(last_result)
                # _LAST_RUN_DST = the file really saved by run() -> the real name at
                # download time.
                img_paths.append(_LAST_RUN_DST)
                reports.append((f"**{i + 1}/{n}** (seed {s})  \n" if n > 1 else "") + report)
            return _done(images, "  \n".join(reports), img_paths)
        # txt2img (batch image_number)
        n = max(1, int(image_number))
        images, img_paths, total_t = [], [], 0.0
        for i in range(n):
            if cz_pipeline._STOP:
                _log(f"stop requested after {i}/{n} image(s)")
                break
            s = base_seed if cz_pipeline._NO_SEED_INCREMENT else base_seed + i
            progress(i / n, desc=f"Image {i + 1}/{n}")
            # {a|b|c} variants + wildcards + LoRAs + a random style, per image (seed s)
            fp, fn, chosen, _missing = _prep(s, i)
            if _missing:
                return _lora_stop(_missing, images, [], img_paths)
            if style_random:
                _log(f"random style #{i + 1}: {chosen}")
            img, t = cz_pipeline.retry_on_oom("txt2img", txt2img_run, fp, width, height,
                                              gen_steps, s, fn, upscale=False,
                                              steps=refine_steps)
            total_t += t["txt2img"]
            tag, gmode = "txt2img", "txt2img"
            base_img = img   # the txt2img image before any upscale
            # Optional chaining: an upscale (ESRGAN + refine) on the generated image,
            # with no manual action. Reuses the same pipeline as the Upscale/img2img tab.
            if auto_upscale:
                progress((i + 0.5) / n, desc=f"Upscaling {i + 1}/{n}")
                eff_denoise = float(denoise) if do_refine else 0.0
                img, ut = cz_pipeline.retry_on_oom(
                    "upscale", process_one,
                    base_img, esrgan_model, factor, eff_denoise, refine_steps, fp, s,
                    tile, overlap, refine_tile=refine_tile, refine_overlap=refine_overlap,
                    do_esrgan=bool(do_esrgan), refine_first=bool(refine_first))
                total_t += ut.get("esrgan", 0.0) + ut.get("refine", 0.0)
                tag, gmode = "upscaled", "txt2img+upscale"
                # Option: ALSO save the original txt2img image (before the upscale).
                if cz_pipeline._SAVE_PRE_UPSCALE and save_mode != "display":
                    try:
                        pre_dst = build_output_path(None, save_mode, output_dir, output_format,
                                                    tag="txt2img", seed=s, size=base_img.size,
                                                    index=(i + 1 if n > 1 else 0))
                        if pre_dst:
                            save_image(base_img, pre_dst, output_format, meta=_gen_meta(
                                "txt2img", fp, fn, s, gen_steps, cz_pipeline.GUIDANCE,
                                base_img.size, styles=chosen))
                            _dbg(f"saved pre-upscale: {pre_dst}")
                    except Exception as e:
                        _dbg(f"pre-upscale save failed: {e}")
            # The auto detailer (faces then hands) on the FINAL image (after the
            # upscale, if any). The order: faces first (the most looked-at area), hands
            # after.
            # _nf/_nh: -1 = the pass was not attempted, -2 = the pass crashed, >=0 = the
            # areas refined.
            # Written into the metadata ('detail_faces_run'/'detail_hands_run'): the ticked
            # box does NOT say whether the pass really ran (a detector that crashes or finds
            # nothing = a mute pass), and the open mosaic bug demands being able to date a
            # detailer's LAST real run from the sidecars alone.
            _nf = _nh = -1
            if cz_detailer.DETAILER_ENABLED:
                progress((i + 0.85) / n, desc=f"Detailing faces {i + 1}/{n}")
                try:
                    img, _nf = cz_detailer.detail_faces(
                        img, fp, s, steps=int(refine_steps),
                        progress=lambda t: progress((i + 0.9) / n, desc=t))
                except Exception as e:
                    _nf = -2
                    _log(f"detailer failed: {e}")
            if cz_detailer.HAND_ENABLED:
                progress((i + 0.92) / n, desc=f"Detailing hands {i + 1}/{n}")
                try:
                    img, _nh = cz_detailer.detail_hands(
                        img, fp, s, steps=int(refine_steps),
                        progress=lambda t: progress((i + 0.95) / n, desc=t))
                except Exception as e:
                    _nh = -2
                    _log(f"hand detailer failed: {e}")
            images.append(img)
            dst = None
            if save_mode != "display":
                try:
                    dst = build_output_path(None, save_mode, output_dir, output_format,
                                            tag=tag, seed=s, size=img.size,
                                            index=(i + 1 if n > 1 else 0))
                    if dst:
                        save_image(img, dst, output_format, meta=_gen_meta(
                            gmode, fp, fn, s, gen_steps, cz_pipeline.GUIDANCE,
                            img.size, styles=chosen,
                            extra={"detail_faces_run": _nf, "detail_hands_run": _nh}))
                        _dbg(f"saved: {dst}")
                except Exception as e:
                    dst = None
                    _dbg(f"save failed: {e}")
            img_paths.append(dst)
            cz_pipeline.release_vram()   # as in Omni: the cache goes back to the driver
        progress(1.0, desc="Done")
        if not images:
            return _done([], "Stopped before any image.")
        suffix = " (stopped)" if cz_pipeline._STOP else ""
        _label = "txt2img+upscale" if auto_upscale else "txt2img"
        rep = (f"{_label} x{len(images)} - **{images[0].size[0]}x{images[0].size[1]}** "
               f"in **{total_t:.1f}s**{suffix}")
        return _done(images, rep, img_paths)
    finally:
        cz_pipeline._PROGRESS = None


def _pick_download(evt: gr.SelectData):
    """A click on an image of the result -> a Download button pointing at the REAL file
    (with its disk name), instead of the Gradio gallery's generic 'image'."""
    try:
        v = evt.value
        path = None
        if isinstance(v, dict):
            img = v.get("image")
            if isinstance(img, dict):
                path = img.get("path") or img.get("name")
            path = path or v.get("path") or v.get("name")
        elif isinstance(v, (list, tuple)) and v:
            path = v[0]
        elif isinstance(v, str):
            path = v
        if path and os.path.isfile(str(path)):
            return gr.DownloadButton(value=str(path), visible=True)
    except Exception:
        pass
    return gr.DownloadButton(visible=False)


# ---- Job queue: complete setting snapshots stacked up, run in series ----
# Config: the "job_queue" block of config.txt. enabled=false -> NO component is created and
# no handler is wired (the zero-cost contract when off).
_JQ_CFG = CONFIG.get("job_queue") if isinstance(CONFIG.get("job_queue"), dict) else {}
JOB_QUEUE_ENABLED = bool(_JQ_CFG.get("enabled", True))

# Indices inside _gen_inputs (to be kept in sync with the list in build_ui).
_Q_HISTORY_IDX = 34   # the session history is injected LIVE at run time, not taken from the snapshot
_Q_IDX = {"prompt": 0, "use_input": 4, "width": 13, "height": 14,
          "gen_steps": 15, "image_number": 16, "seed": 17}


def _q_model_state():
    """A snapshot of the GLOBAL model state (outside _gen_inputs): checkpoint/transformer,
    text encoder, active LoRAs, sampler/schedule. Makes every job self-contained and
    reproducible."""
    return {"base_repo": cz_pipeline.BASE_REPO,
            "transformer": cz_pipeline.ZIMAGE_TRANSFORMER,
            "loras": list(cz_pipeline.LORAS),
            "sampler": cz_pipeline.SAMPLER,
            "schedule": cz_pipeline.SCHEDULE,
            "text_encoder": cz_pipeline.TEXT_ENCODER}


def _q_restore_model_state(ms):
    """Restores a job's model state through the existing setters -> free_vram() fires
    automatically if (and only if) the model changes between two jobs."""
    if ms.get("base_repo"):
        set_zimage_model(ms["base_repo"])
    set_zimage_transformer(ms.get("transformer") or "")
    # The text encoder: 'text_encoder' missing = a snapshot from before the option ->
    # we leave it alone.
    if "text_encoder" in ms:
        cz_pipeline.set_text_encoder(ms.get("text_encoder") or "")
    set_loras([(p, w) for p, w in (ms.get("loras") or [])])
    set_sampler(ms.get("sampler") or "euler")
    set_schedule(ms.get("schedule") or "sgm_uniform")


def _q_label(vals, ms):
    """A readable label for a job (its key parameters) from the snapshot.

    The PROMPT comes first and the fields are pipe-separated: in a clickable list each row
    is read left to right, and what tells two jobs apart is almost always the prompt, not
    the mode. The rest keeps the same fields in the same words, so a label stays greppable.
    """
    mode = "img2img" if vals[_Q_IDX["use_input"]] else "txt2img"
    model = os.path.basename(str(ms.get("transformer") or ms.get("base_repo") or "?"))
    n = max(1, int(vals[_Q_IDX["image_number"]] or 1))
    seed = int(vals[_Q_IDX["seed"]] if vals[_Q_IDX["seed"]] is not None else -1)
    p = str(vals[_Q_IDX["prompt"]] or "").strip().replace("\n", " ")
    parts = []
    if p:
        parts.append(f"{p[:48]}{'…' if len(p) > 48 else ''}")
    parts += [mode, model,
              f"{int(vals[_Q_IDX['width']])}x{int(vals[_Q_IDX['height']])}",
              f"{int(vals[_Q_IDX['gen_steps']])} steps", f"seed {seed}", f"x{n}"]
    return " | ".join(parts)


def _q_choices(items):
    """The job list as (label, index) pairs, for the tickable list.

    Shared with build_ui on purpose. The components used to be built EMPTY while the
    accordion title and the + Queue button were computed from the restored queue, so a
    restart showed "Job queue (2 restored)", "+ Queue (2)" and an empty list -- nothing
    renders the queue at page load, only an interaction does. Going through one function
    is what stops the two sides drifting again.

    '▶' marks the job that runs NEXT: the head of the queue, nothing to do with the
    selection -- you can move or remove a job other than the one about to run.
    """
    return [(f"#{i + 1} {'▶ ' if i == 0 else ''}{it['label']}", i)
            for i, it in enumerate(items)]


def _q_summary(items):
    """The one-line summary under the list (it used to repeat the list itself)."""
    return (f"*{len(items)} job(s) queued — ▶ #1 runs next.*" if items
            else "*Queue empty.*")


def _q_picked(items, sel):
    """`sel` -> a sorted list of valid indices. The panel sends a list (a CheckboxGroup),
    the callers that touch one job send a bare index, and a fresh page sends None."""
    if sel is None:
        picked = []
    elif isinstance(sel, (list, tuple, set)):
        picked = [int(s) for s in sel]
    else:
        picked = [int(sel)]
    return sorted({i for i in picked if 0 <= i < len(items)})


def _q_move_many(items, sels, delta):
    """Moves EVERY checked job one step (-1 up, +1 down), relative order kept.

    A job blocked by the edge -- or by another CHECKED job that is itself blocked -- stays
    where it is, so a selected block pressed against the top does not scramble when Up is
    pressed again: it simply stops. Going up, the topmost selected job is handled first
    (and the other way for down), otherwise they would swap with each other instead of
    moving past the unselected ones.

    Mutates the list IN PLACE (see _ui_queue_run) and returns (items, the new selection) --
    the selection follows the jobs, which is the whole point of pressing Up twice.
    """
    if not isinstance(items, list):
        items = []
    idx = _q_picked(items, sels)
    if not idx:
        return items, []
    step = -1 if int(delta) < 0 else 1
    here = set(idx)                       # where the checked jobs are, as we move them
    for i in (idx if step < 0 else reversed(idx)):
        j = i + step
        if not (0 <= j < len(items)) or j in here:
            continue                      # the edge, or another checked job
        items[i], items[j] = items[j], items[i]
        here.discard(i)
        here.add(j)
    return items, sorted(here)


def _q_remove_many(items, sels):
    """Removes every checked job. Mutates IN PLACE; the selection comes back EMPTY rather
    than landing on a neighbour: a second Remove on a selection you did not choose would
    delete a job you never ticked."""
    if not isinstance(items, list):
        items = []
    for i in reversed(_q_picked(items, sels)):     # from the end: the indices stay valid
        items.pop(i)
    return items, []


def _q_render(items, sel=None):
    """UI updates from the queue: (the job list, a one-line summary, the button label).

    The first element drives a gr.CheckboxGroup -- one tickable row per job -- and NOT a
    dropdown any more: reading the queue in one widget and selecting in another was two
    places for one thing, and ticking several is what makes removing five of eight jobs one
    Remove instead of ten clicks. It takes the same update shape as a dropdown, so this
    function keeps its arity and its eleven callers are untouched.

    `sel` is normalised through _q_picked, so a caller may pass a list, a bare index or
    None: the ones that act on a single job did not have to change.

    '▶' marks the job that runs NEXT, which is the head of the queue and has nothing to do
    with the selection: you can move or remove a job other than the one about to run.

    The Markdown stopped being a list for the same reason -- it duplicated the rows -- and
    is now a one-line summary.
    """
    return (gr.update(choices=_q_choices(items), value=_q_picked(items, sel)),
            _q_summary(items), gr.update(value=f"+ Queue ({len(items)})"))


# --- Queue persistence (survives a restart / a crash) ---------------
# A night's queue represents hours of settings: losing it because the app restarted is the
# worst scenario. Saved on every mutation AND after every job.
_Q_STORE = os.path.join(HERE, "cache", "queue.json")
_Q_ASSETS = os.path.join(HERE, "cache", "queue_assets")
Q_PERSIST = bool(_JQ_CFG.get("persist", True))


def _q_json_ready(v, assets):
    """Converts a Gradio component's value to JSON. The images (an input, a mask editor)
    are written next to it and replaced by their path; whatever is not serialisable becomes
    None rather than failing the whole save."""
    from PIL import Image as _Img
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, _Img.Image):
        os.makedirs(assets, exist_ok=True)
        p = os.path.join(assets, f"q_{abs(hash((id(v), v.size)))}.png")
        v.save(p)
        return {"__img__": p}
    if isinstance(v, dict):
        return {k: _q_json_ready(x, assets) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_q_json_ready(x, assets) for x in v]
    return None


def _q_json_restore(v):
    from PIL import Image as _Img
    if isinstance(v, dict):
        p = v.get("__img__")
        if p:
            try:
                return _Img.open(p).convert("RGB") if os.path.isfile(p) else None
            except Exception:
                return None
        return {k: _q_json_restore(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_q_json_restore(x) for x in v]
    return v


def _q_persist(items):
    """Writes the queue to disk (best effort, never blocking for the UI)."""
    if not Q_PERSIST:
        return
    try:
        os.makedirs(os.path.dirname(_Q_STORE), exist_ok=True)
        out = []
        for job in (items or []):
            vals = list(job.get("vals") or [])
            if len(vals) > _Q_HISTORY_IDX:
                vals[_Q_HISTORY_IDX] = None      # the history is injected at run time, not stored
            out.append({"vals": _q_json_ready(vals, _Q_ASSETS),
                        "ms": _q_json_ready(job.get("ms"), _Q_ASSETS),
                        "label": job.get("label", ""),
                        "xyz": job.get("xyz")})
        tmp = _Q_STORE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "jobs": out}, f)
        os.replace(tmp, _Q_STORE)
    except Exception as e:
        _log(f"queue not saved ({e})", mod="queue")


def _q_load():
    """Reloads the queue from disk at startup ([] when absent/unreadable)."""
    if not Q_PERSIST or not os.path.isfile(_Q_STORE):
        return []
    try:
        with open(_Q_STORE, encoding="utf-8") as f:
            data = json.load(f)
        jobs = []
        for j in data.get("jobs") or []:
            ms = _q_json_restore(j.get("ms")) or {}
            # the LoRAs are (path, weight) pairs: JSON returns them as lists
            ms["loras"] = [tuple(x) for x in (ms.get("loras") or []) if x]
            jobs.append({"vals": _q_json_restore(j.get("vals")) or [],
                         "ms": ms, "label": j.get("label", ""), "xyz": j.get("xyz")})
        if jobs:
            _log(f"{len(jobs)} job(s) restored from the previous session", mod="queue")
        return jobs
    except Exception as e:
        _log(f"queue not restored ({e})", mod="queue")
        return []


def _ui_queue_add(*args):
    """'+ Queue': freezes the 36 current values + the global model state, stacks them.
    An IN-PLACE mutation of the state list (a shared object): a 'Run queue' already in
    flight therefore sees the jobs added on the fly and runs them (see _ui_queue_run)."""
    *vals, items = args
    job = {"vals": list(vals), "ms": _q_model_state()}
    job["label"] = _q_label(job["vals"], job["ms"])
    if not isinstance(items, list):
        items = []
    items.append(job)
    _log(f"job added ({len(items)} queued): {job['label']}", mod="queue")
    _q_persist(items)
    return (items, *_q_render(items, len(items) - 1))


def _ui_queue_move(items, sel, delta):
    """Up / Down: every TICKED job moves one step, relative order kept."""
    items, sel = _q_move_many(items, sel, delta)
    _q_persist(items)
    return (items, *_q_render(items, sel))


def _ui_queue_remove(items, sel):
    """Remove: every TICKED job goes, in one click."""
    items, sel = _q_remove_many(items, sel)
    _q_persist(items)
    return (items, *_q_render(items, sel))


def _ui_queue_clear(items):
    """Empties the queue IN-PLACE: this also interrupts the stacking of a running run."""
    _log("queue cleared", mod="queue")
    if isinstance(items, list):
        items.clear()
    else:
        items = []
    _q_persist(items)
    return (items, *_q_render(items))


def _ui_queue_reload():
    """Re-seeds the queue panel from DISK on every page load.

    _q_restored is read once, when build_ui runs, and gr.State hands each session a copy
    of it. So the module-level snapshot never changes: clear the queue, reload the page,
    and the cleared jobs came back while queue.json said 0. Building the panel from that
    snapshot fixed the empty list but inherited the staleness.

    Reading the file here is what makes a page load agree with what is persisted -- and
    _q_persist writes on every mutation, so the file is the live truth.
    """
    items = _q_load()
    return (items, *_q_render(items))


_QUEUE_PAUSE = False


def _q_request_pause():
    """A soft PAUSE of the queue: the running job FINISHES cleanly, then the queue
    suspends itself (Run queue resumes it). Unlike Stop, which interrupts the render in
    mid-flight - and now leaves the interrupted job IN THE QUEUE so that it is re-run whole
    on resume (before, it was thrown away)."""
    global _QUEUE_PAUSE
    _QUEUE_PAUSE = True
    _log("pause requested: finishing the current job, then halting", mod="queue")
    return "*⏸ Pause requested — the current job will finish, then the queue halts.*"


def _ui_queue_run(items, history, progress=gr.Progress(track_tqdm=True)):
    """Runs the queue in series. Each job restores its model state (an automatic VRAM
    purge on a change) then replays _ui_generate.

    Two ways to stop, both WITHOUT losing jobs (the queue is persisted):
      - ⏸ Pause: finishes the running job then suspends; the rest remain.
      - Stop: interrupts the job in mid-flight; the INTERRUPTED job stays in the queue
        (it was not done) and will be re-run whole on resume.

    We operate IN-PLACE on the shared state object (no copy): the jobs added during the
    run (through '+ Queue') are therefore taken into account and run on the fly, and the
    return value never overwrites the queue with a stale snapshot.
"""
    global _QUEUE_PAUSE
    _QUEUE_PAUSE = False
    if not isinstance(items, list):
        items = []
    if not items:
        return (items, *_q_render(items), gr.update(), "*Queue empty.*", history, history)
    done, gallery_all, rep = 0, [], ""
    touched_gids = set()
    while items:
        job = items[0]
        _log(f"running job {done + 1} ({len(items) - 1} more queued): {job['label']}", mod="queue")
        try:
            _q_restore_model_state(job["ms"])
            vals = list(job["vals"])
            vals[_Q_HISTORY_IDX] = history
            g, rep, history, _hg = _ui_generate(*vals, progress=progress)
            gallery_all.extend(list(g or []))
            # A cell of an X/Y/Z grid: remembers the 1st image (downscaled) for the
            # contact sheet.
            xj = job.get("xyz")
            if xj and g:
                try:
                    im = _as_pil(g[0])
                    if im is not None:
                        im = im.copy()
                        im.thumbnail((XYZ_THUMB, XYZ_THUMB), Image.LANCZOS)
                        meta = _XYZ_PENDING.get(xj["gid"])
                        if meta is not None:
                            meta.setdefault("cells", {})[(xj["ix"], xj["iy"], xj["iz"])] = im
                            touched_gids.add(xj["gid"])
                except Exception as e:
                    _log(f"cell capture failed ({e})", mod="xyz")
        except Exception as e:
            _log(f"job failed ({e}); continuing with next", mod="queue")
            rep = f"Job failed: {e}"
        if cz_pipeline._STOP:
            # A job INTERRUPTED in mid-flight: it stays at the head of the queue (it
            # was not finished) and will be re-run whole on resume.
            _q_persist(items)
            _log(f"stopped mid-job; the interrupted job stays queued "
                 f"({len(items)} job(s) in the queue)", mod="queue")
            break
        done += 1
        items.pop(0)
        # Persisted after EVERY job: a crash / a power cut in the middle of a night's
        # queue only costs the running job, not the ones after it.
        _q_persist(items)
        if _QUEUE_PAUSE:
            _log(f"paused after the current job; {len(items)} job(s) remaining",
                 mod="queue")
            break
    # Assembling the X/Y/Z contact sheets touched during this run (cells accumulated
    # across pause/resume). A gid is freed once no job of that grid is in the queue any
    # more.
    for gid in sorted(touched_gids):
        meta = _XYZ_PENDING.get(gid)
        if not meta:
            continue
        try:
            for p in _xyz_assemble(meta, meta.get("cells", {}), thumb=XYZ_THUMB):
                gallery_all.append(_dl_path(Image.open(p), p))
        except Exception as e:
            _log(f"assembly failed ({e})", mod="xyz")
        if not any((j.get("xyz") or {}).get("gid") == gid for j in items):
            _XYZ_PENDING.pop(gid, None)
    if items and cz_pipeline._STOP:
        status = (f"Queue stopped after {done} completed job(s) — the interrupted "
                  f"job stays queued, {len(items)} remaining (Run queue to resume).")
    elif items and _QUEUE_PAUSE:
        status = f"⏸ Queue paused after {done} job(s) — {len(items)} remaining (Run queue to resume)."
    else:
        status = f"Queue done: {done} job(s)."
    return (items, *_q_render(items), gallery_all, f"{status}  \n{rep}", history, history)


# ---- X/Y/Z grid: parameter combos -> Job queue jobs + an annotated contact sheet ----
# Config: the "xyz_grid" block of config.txt. Requires job_queue (it reuses the snapshots,
# the runner and the Stop pause). enabled=false -> no component, zero cost.
_XYZ_CFG = CONFIG.get("xyz_grid") if isinstance(CONFIG.get("xyz_grid"), dict) else {}
XYZ_FEATURE_ENABLED = bool(_XYZ_CFG.get("enabled", True))          # feature (UI + CLI)
XYZ_ENABLED = XYZ_FEATURE_ENABLED and JOB_QUEUE_ENABLED            # panneau UI (via la file)
XYZ_MAX_JOBS = int(_XYZ_CFG.get("max_jobs", 100))
XYZ_THUMB = int(_XYZ_CFG.get("thumb", 512))

# Axis table: kind=val -> _gen_inputs[idx] on the UI side, an abstract param on the CLI
# side (cz_cli --xyz); kind=ms -> model state; the special kinds are handled in _xyz_apply.
# choices=callable -> a closed list evaluated at build time.
_XYZ_AXES = {
    "(none)":       None,
    "Checkpoint":   {"kind": "checkpoint"},
    "Sampler":      {"kind": "ms", "key": "sampler", "choices": lambda: list(SAMPLER_CHOICES)},
    # SCHEDULE_INPUTS rather than SCHEDULE_CHOICES: 'simple' (an alias of sgm_uniform)
    # is accepted here too -- this is precisely where a CivitAI recipe gets copied as is.
    "Schedule":     {"kind": "ms", "key": "schedule", "choices": lambda: list(SCHEDULE_INPUTS)},
    "Steps":        {"kind": "val", "idx": 15, "cast": int, "param": "gen_steps"},
    "Guidance":     {"kind": "val", "idx": 18, "cast": float, "param": "guidance"},
    "Seed":         {"kind": "val", "idx": 17, "cast": int, "param": "seed"},
    "ESRGAN model": {"kind": "val", "idx": 20, "cast": str, "param": "esrgan",
                     "choices": lambda: list_esrgan_models()},
    "Factor":       {"kind": "val", "idx": 24, "cast": float, "param": "factor"},
    "Denoise":      {"kind": "val", "idx": 25, "cast": float, "param": "denoise"},
    "Tile":         {"kind": "val", "idx": 27, "cast": int, "param": "tile"},
    "Refine tile":  {"kind": "val", "idx": 29, "cast": int, "param": "refine_tile"},
    "LoRA weight":  {"kind": "lora_weight"},
    # Comparing several LoRAs in slot 1: epochs of the same training run, CivitAI
    # versions of the same model. The current weight is kept; the "LoRA + weight" axis
    # varies both together ("my_lora.safetensors:0.8").
    "LoRA":         {"kind": "lora_name"},
    "LoRA + weight": {"kind": "lora_name_weight"},
    "Performance":  {"kind": "performance"},
    # An A/B test of WHOLE prompts: each value replaces the entire prompt (the quotes
    # protect the internal commas). Different from Prompt S/R, which only replaces one
    # term.
    "Prompt":       {"kind": "prompt"},
    "Prompt S/R":   {"kind": "sr"},
}


# Autosuggest for the value fields (the "suggest" subkey of the xyz_grid block).
XYZ_SUGGEST = bool(_XYZ_CFG.get("suggest", True))

# Classic calibration values offered for the numeric axes.
_XYZ_CALIB = {
    "Steps": "4, 8, 12, 20, 28",
    "Guidance": "0, 2, 3.5, 5",
    "Seed": "-1, 42, 1234",
    "Factor": "1.5, 2, 3, 4",
    "Denoise": "0.2, 0.3, 0.4",
    "Tile": "384, 512, 768",
    "Refine tile": "0, 768, 1024",
    "LoRA weight": "0.4, 0.7, 1.0",
}


def _xyz_csv_join(values):
    """Joins values into CSV that _xyz_parse_values can parse back: quotes the ones that
    contain a comma or a quote (doubling the internal quotes)."""
    out = []
    for v in map(str, values):
        if "," in v or '"' in v:
            out.append('"' + v.replace('"', '""') + '"')
        else:
            out.append(v)
    return ", ".join(out)


def _xyz_current_lora_weight(default=0.8):
    """The weight of the first active LoRA slot, to pre-fill the 'LoRA + weight' axis and
    to keep the current setting when the 'LoRA' axis only varies the name."""
    try:
        cur = list(cz_pipeline.LORAS or [])
        if cur:
            return float(cur[0][1])
    except Exception:
        pass
    return float(default)


def _xyz_suggestions(axis):
    """An axis' contextual suggestions: (insertable text, placeholder). The app's closed
    lists for the finite choices, calibration for the numeric ones, help for S/R."""
    spec = _XYZ_AXES.get(axis)
    if not spec:
        return "", "pick an axis first"
    kind = spec.get("kind")
    if kind == "prompt":
        return "", 'prompt A, "prompt B, with a comma", prompt C  (__wildcards__ ok)'
    if kind == "sr":
        return "", 'search term, replacement1, "replacement, with comma", ...'
    if kind == "checkpoint":
        names = ZIMAGE_BASE_REPOS + list_checkpoints()
        return _xyz_csv_join(names), f"e.g. {_xyz_csv_join(names[:2])}"
    if kind in ("lora_name", "lora_name_weight"):
        names = ["None"] + list_loras()
        if kind == "lora_name_weight":
            # the current weight is appended: the inserted list is directly editable,
            # only the numbers are left to change.
            w = _xyz_current_lora_weight()
            names = [n if n == "None" else f"{n}:{w}" for n in names]
        ph = (f"e.g. {_xyz_csv_join(names[1:3])}" if len(names) > 1
              else f"no LoRA found in {cz_pipeline.LORAS_DIR}")
        return _xyz_csv_join(names), ph
    if kind == "performance":
        names = list(PERFORMANCE)
        return _xyz_csv_join(names), f"e.g. {_xyz_csv_join(names[:2])}"
    choices = spec.get("choices")
    if choices:
        try:
            names = list(choices())
        except Exception:
            names = []
        return _xyz_csv_join(names), (f"e.g. {_xyz_csv_join(names[:3])}" if names else "no items found")
    calib = _XYZ_CALIB.get(axis, "")
    return calib, (f"e.g. {calib}" if calib else "comma-separated values")


def _ui_xyz_axis_changed(axis):
    """Changes the axis -> the values field's contextual placeholder."""
    _fill, ph = _xyz_suggestions(axis)
    return gr.update(placeholder=ph)


def _ui_xyz_fill(axis, current):
    """The suggest button: inserts the complete list (closed choices / calibration) when
    the field is empty, otherwise leaves the user's input alone."""
    fill, _ph = _xyz_suggestions(axis)
    if not fill or (current or "").strip():
        return gr.update()
    return gr.update(value=fill)


def _xyz_parse_values(s):
    """Parses a CSV value field; the quotes protect the commas (the csv stdlib). Returns
    the list of non-empty values."""
    if not (s or "").strip():
        return []
    row = next(csv.reader([s], skipinitialspace=True))
    return [v.strip() for v in row if v.strip()]


def _xyz_match(value, choices):
    """Resolves `value` inside a closed list: an exact case-insensitive match, otherwise a
    unique substring. Returns (choice, None) or (None, an error message)."""
    v = str(value).lower().strip()
    exact = [c for c in choices if str(c).lower() == v]
    if exact:
        return exact[0], None
    part = [c for c in choices if v in str(c).lower()]
    if len(part) == 1:
        return part[0], None
    if not part:
        return None, f"'{value}' not found (choices: {', '.join(map(str, choices))[:120]})"
    return None, f"'{value}' is ambiguous ({', '.join(map(str, part))[:120]})"


def _xyz_validate_axis(name, raw_values, base_vals, base_ms):
    """Validates/normalises an axis' values BEFORE the build. Returns (values, None) or
    (None, an error message)."""
    spec = _XYZ_AXES.get(name)
    if not spec:
        return None, f"unknown axis '{name}'"
    if not raw_values:
        return None, f"{name}: no values"
    kind = spec.get("kind")
    if kind == "prompt":
        # whole prompts, as they are (the quotes have already protected the commas)
        return [str(v) for v in raw_values], None
    if kind == "sr":
        term = raw_values[0]
        if len(raw_values) < 2:
            return None, "Prompt S/R needs the search term + at least one replacement"
        if term not in str(base_vals[_Q_IDX["prompt"]] or ""):
            return None, f"Prompt S/R: '{term}' not found in the prompt"
        return list(raw_values), None
    if kind == "lora_weight":
        if not base_ms.get("loras"):
            return None, "LoRA weight: no active LoRA (pick one in Models first)"
        try:
            return [float(v) for v in raw_values], None
        except ValueError as e:
            return None, f"LoRA weight: {e}"
    if kind == "performance":
        out = []
        for v in raw_values:
            m, err = _xyz_match(v, list(PERFORMANCE))
            if err:
                return None, f"Performance: {err}"
            out.append(m)
        return out, None
    if kind == "checkpoint":
        choices = ZIMAGE_BASE_REPOS + list_checkpoints()
        out = []
        for v in raw_values:
            m, err = _xyz_match(v, choices)
            if err:
                return None, f"Checkpoint: {err}"
            out.append(m)
        return out, None
    if kind in ("lora_name", "lora_name_weight"):
        choices = list_loras()
        if not choices:
            return None, f"LoRA: no file found in {cz_pipeline.LORAS_DIR}"
        out = []
        for v in raw_values:
            raw = str(v).strip()
            weight = None
            if kind == "lora_name_weight":
                raw, _, w = raw.rpartition(":")   # the last ':' -> Windows paths get through
                if not raw:
                    return None, (f"LoRA + weight: '{v}' must be written name:weight "
                                  "(e.g. my_lora.safetensors:0.8)")
                try:
                    weight = float(w.strip().replace(",", "."))
                except ValueError:
                    return None, f"LoRA + weight: invalid weight in '{v}' (expected name:0.8)"
                raw = raw.strip()
            if raw.lower() in ("none", "-"):      # the control cell: no LoRA at all
                out.append(("None", weight))
                continue
            m, err = _xyz_match(raw, choices)
            if err:
                return None, f"LoRA: {err}"
            out.append((m, weight))
        return out, None
    choices = spec.get("choices")
    if choices:
        out = []
        for v in raw_values:
            m, err = _xyz_match(v, choices())
            if err:
                return None, f"{name}: {err}"
            out.append(m)
        return out, None
    cast = spec.get("cast", str)
    try:
        return [cast(v) for v in raw_values], None
    except ValueError:
        return None, f"{name}: non-numeric value in {raw_values}"


def _xyz_apply(name, value, vals, ms):
    """Applies an axis' value to a snapshot (vals, ms) — an in-place mutation."""
    spec = _XYZ_AXES[name]
    kind = spec.get("kind")
    if kind == "val":
        vals[spec["idx"]] = value
    elif kind == "ms":
        ms[spec["key"]] = value
    elif kind == "checkpoint":
        if value in ZIMAGE_BASE_REPOS:
            ms["base_repo"], ms["transformer"] = value, None
        else:
            ms["transformer"] = resolve_checkpoint(value)
    elif kind == "lora_weight":
        ms["loras"] = [(p, float(value)) for p, _w in (ms.get("loras") or [])]
    elif kind in ("lora_name", "lora_name_weight"):
        name, weight = value
        if weight is None:                       # the "LoRA" axis: the current weight is kept
            cur = list(ms.get("loras") or [])
            weight = float(cur[0][1]) if cur else _xyz_current_lora_weight()
        if name == "None":
            ms["loras"] = []
        else:
            # replaces slot 1 and leaves the other active slots untouched
            rest = list(ms.get("loras") or [])[1:]
            ms["loras"] = [(_path_for_lora(name), float(weight))] + rest
    elif kind == "performance":
        st, g = PERFORMANCE[value]
        vals[_Q_IDX["gen_steps"]], vals[18] = int(st), float(g)
    elif kind == "prompt":
        vals[_Q_IDX["prompt"]] = str(value)
    elif kind == "sr":
        term = spec["_term"]
        if str(value) != term:
            vals[_Q_IDX["prompt"]] = str(vals[_Q_IDX["prompt"]] or "").replace(term, str(value))


def _xyz_fmt_value(axis, value, maxlen=28):
    """A short label for an axis value, for the job label and for the contact sheet's
    headers. The LoRA axes carry (name, weight) tuples and long file names: so the base name
    without its extension is shown, truncated from the LEFT — the LoRAs being compared often
    differ only by their suffix (..._e000010 / ..._e000020), and cutting the end would make
    every column look identical.
"""
    kind = (_XYZ_AXES.get(axis) or {}).get("kind")
    if kind == "prompt":
        # long prompts -> the start of the prompt (that is where what varies in an A/B
        # goes)
        s = " ".join(str(value).split())
        return s if len(s) <= maxlen else s[:maxlen - 3] + "..."
    if kind not in ("lora_name", "lora_name_weight"):
        return str(value)
    name, weight = value if isinstance(value, tuple) else (value, None)
    if name != "None":
        name = os.path.splitext(os.path.basename(str(name)))[0]
    if len(name) > maxlen:
        name = "..." + name[-(maxlen - 3):]
    if weight is not None:
        w = int(weight) if float(weight) == int(weight) else weight
        name = f"{name}@{w}"
    return name


def _xyz_build_jobs(axes, base_vals, base_ms):
    """Builds the jobs of the cross product. axes = an ordered list [(name, values)] for
    X (required), Y, Z (optional). Returns (jobs, meta) — meta describes the contact sheet."""
    gid = time.strftime("%Y%m%d_%H%M%S")
    (xn, xv) = axes[0]
    (yn, yv) = axes[1] if len(axes) > 1 else (None, [None])
    (zn, zv) = axes[2] if len(axes) > 2 else (None, [None])
    # Prompt S/R: remembers the term searched for (the 1st value) for _xyz_apply.
    for n, v in axes:
        if _XYZ_AXES[n].get("kind") == "sr":
            _XYZ_AXES[n]["_term"] = str(v[0])
    jobs = []
    for iz, z in enumerate(zv):
        for iy, y in enumerate(yv):
            for ix, x in enumerate(xv):
                vals, ms = list(base_vals), dict(base_ms, loras=list(base_ms.get("loras") or []))
                _xyz_apply(xn, x, vals, ms)
                if yn is not None:
                    _xyz_apply(yn, y, vals, ms)
                if zn is not None:
                    _xyz_apply(zn, z, vals, ms)
                parts = ([f"{xn}={_xyz_fmt_value(xn, x)}"]
                         + ([f"{yn}={_xyz_fmt_value(yn, y)}"] if yn else [])
                         + ([f"{zn}={_xyz_fmt_value(zn, z)}"] if zn else []))
                jobs.append({"vals": vals, "ms": ms, "label": "xyz · " + " · ".join(parts),
                             "xyz": {"gid": gid, "ix": ix, "iy": iy, "iz": iz}})
    meta = {"gid": gid, "x": (xn, [_xyz_fmt_value(xn, v) for v in xv]),
            "y": (yn, [_xyz_fmt_value(yn, v) for v in yv]) if yn else None,
            "z": (zn, [_xyz_fmt_value(zn, v) for v in zv]) if zn else None,
            "out_dir": str(base_vals[32] or DEFAULT_OUTPUT_DIR)}
    return jobs, meta


def _as_pil(item):
    """A PIL from a gallery item (_dl_path: a str path or a PIL)."""
    if isinstance(item, str):
        return Image.open(item).convert("RGB")
    if isinstance(item, (tuple, list)) and item:
        return _as_pil(item[0])
    return item.convert("RGB") if item is not None else None


def _xyz_font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _xyz_assemble(meta, cells, thumb=512):
    """Assembles the annotated contact sheets (one per Z value): X in columns, Y in rows,
    letterboxed `thumb`px thumbnails, margins for the labels. cells = {(ix,iy,iz): PIL}.
    Returns the list of saved paths."""
    from PIL import ImageDraw
    xn, xv = meta["x"]
    yn, yv = meta["y"] if meta["y"] else (None, [""])
    zn, zv = meta["z"] if meta["z"] else (None, [""])
    left = 200 if yn else 20
    top_hdr, top_lbl = 44, 40
    bg, fg, line = (17, 24, 42), (223, 230, 242), (60, 72, 100)
    f_lbl, f_hdr = _xyz_font(22), _xyz_font(26)
    out_root = _ab_resolve_dir(meta["out_dir"])
    sheet_dir = os.path.join(out_root, f"xyz_{meta['gid']}")
    os.makedirs(sheet_dir, exist_ok=True)
    saved = []
    for iz, z in enumerate(zv):
        w = left + len(xv) * (thumb + 8) + 20
        h = top_hdr + top_lbl + len(yv) * (thumb + 8) + 20
        sheet = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(sheet)
        hdr = f"X: {xn}" + (f"  ·  Y: {yn}" if yn else "") + (f"  ·  Z: {zn} = {z}" if zn else "")
        d.text((left, 10), hdr, fill=fg, font=f_hdr)
        for ix, x in enumerate(xv):
            cx = left + ix * (thumb + 8)
            d.text((cx + 6, top_hdr + 8), str(x)[:40], fill=fg, font=f_lbl)
        for iy, y in enumerate(yv):
            cy = top_hdr + top_lbl + iy * (thumb + 8)
            if yn:
                d.text((10, cy + thumb // 2 - 12), str(y)[:22], fill=fg, font=f_lbl)
            for ix in range(len(xv)):
                cx = left + ix * (thumb + 8)
                img = cells.get((ix, iy, iz))
                if img is None:
                    d.rectangle([cx, cy, cx + thumb, cy + thumb], outline=line, width=2)
                    d.text((cx + thumb // 2 - 8, cy + thumb // 2 - 12), "—", fill=line, font=f_hdr)
                    continue
                t = img.copy()
                t.thumbnail((thumb, thumb), Image.LANCZOS)
                sheet.paste(t, (cx + (thumb - t.width) // 2, cy + (thumb - t.height) // 2))
        suffix = f"_{zn}-{z}" if zn else ""
        safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(suffix))[:60]
        dst = os.path.join(sheet_dir, f"sheet{safe or ''}.png")
        sheet.save(dst)
        saved.append(dst)
        _log(f"sheet saved: {dst}", mod="xyz")
    return saved


def _ui_xyz_build(*args):
    """'Build grid -> queue': validates the axes, produces the combos, stacks the jobs.
    Stacks IN-PLACE on the shared state object (like '+ Queue') to stay coherent with a
    'Run queue' that may be in flight."""
    *gen_vals, xa, xv, ya, yv, za, zv, items = args
    if not isinstance(items, list):
        items = []
    axes_in = [(a, v) for a, v in ((xa, xv), (ya, yv), (za, zv)) if a and a != "(none)"]
    if not axes_in:
        return (items, *_q_render(items), "Pick at least the X axis.")
    names = [a for a, _v in axes_in]
    if len(set(names)) != len(names):
        return (items, *_q_render(items), "Each axis must vary a different parameter.")
    base_ms = _q_model_state()
    axes = []
    for name, raw in axes_in:
        values, err = _xyz_validate_axis(name, _xyz_parse_values(raw), list(gen_vals), base_ms)
        if err:
            return (items, *_q_render(items), f"❌ {err}")
        axes.append((name, values))
    total = 1
    for _n, v in axes:
        total *= len(v)
    if total > XYZ_MAX_JOBS:
        return (items, *_q_render(items),
                f"❌ {total} combos > max_jobs ({XYZ_MAX_JOBS}). Reduce the value lists "
                f"(or raise xyz_grid.max_jobs in config.txt).")
    jobs, meta = _xyz_build_jobs(axes, list(gen_vals), base_ms)
    _XYZ_PENDING[meta["gid"]] = meta
    items += jobs
    _log(f"grid built: {total} job(s) queued (gid {meta['gid']})", mod="xyz")
    return (items, *_q_render(items, len(items) - 1),
            f"Built **{total}** job(s) ({' × '.join(str(len(v)) for _n, v in axes)}). "
            f"Press **Run queue** to execute; the annotated sheet(s) will be saved in "
            f"`xyz_{meta['gid']}/` and shown in the gallery.")


# Contact sheets awaiting assembly: gid -> meta (filled at build time, consumed at
# run time).
_XYZ_PENDING = {}


# ---- Tag autocomplete (prompts): CSVs in tags/ + local assets, a dropdown under the caret ----
# Config: the "tag_autocomplete" block. enabled=false -> no cz_tags import, no download,
# no JS injected (the zero-cost contract when off).
_TAC_CFG = CONFIG.get("tag_autocomplete") if isinstance(CONFIG.get("tag_autocomplete"), dict) else {}
TAGAC_ENABLED = bool(_TAC_CFG.get("enabled", True))
TAGAC_SOURCES = _TAC_CFG.get("sources", [
    "https://raw.githubusercontent.com/DominikDoom/a1111-sd-webui-tagcomplete/main/tags/danbooru.csv",
])
TAGAC_MAX = int(_TAC_CFG.get("max_results", 8))


def _tagac_head():
    """Prepares the autocomplete <script> (or None): downloads the sources once
    (atomically + with progress), builds the client payload (the CSVs' URLs + the local
    wildcards). Any failure -> a warning and the feature is simply absent (the boot goes
    on)."""
    if not TAGAC_ENABLED:
        return None
    try:
        from cz_tags import ensure_tag_sources, list_tag_files
        from cz_assets import TAG_AC_JS
        ensure_tag_sources(TAGAC_SOURCES)
        files = list_tag_files()
        urls = ["/gradio_api/file=" + os.path.abspath(p).replace("\\", "/") for p in files]
        local = [f"__{w}__" for w in list_wildcards()]
        if not urls and not local:
            _log("no tag source available; autocomplete inactive", mod="tagac")
            return None
        js = (TAG_AC_JS.replace("__SRC__", json.dumps(urls))
              .replace("__LOCAL__", json.dumps(local))
              .replace("__MAX__", str(TAGAC_MAX)))
        _log(f"{len(urls)} CSV source(s) + {len(local)} local asset(s)", mod="tagac")
        return "<script>" + js + "</script>"
    except Exception as e:
        _log(f"init failed ({e}); autocomplete disabled", mod="tagac")
        return None


def _xyz_ac_head():
    """The <script> for the autosuggest of the X/Y/Z value fields (or None): after 3
    characters, it offers the checkpoints/LoRAs that are VALID at that moment for the chosen
    axis, and the __wildcards__ on the Prompt / Prompt S/R axes. A failure -> the feature is
    absent, the boot is fine."""
    if not (XYZ_ENABLED and XYZ_SUGGEST):
        return None
    try:
        from cz_assets import XYZ_AC_JS
        sources = {
            "ckpt": ZIMAGE_BASE_REPOS + list_checkpoints(),
            "lora": list_loras(),
            "wc": [f"__{w}__" for w in list_wildcards()],
        }
        rows = [[f"cz_xyz_{a}_axis", f"cz_xyz_{a}_vals"] for a in ("x", "y", "z")]
        js = (XYZ_AC_JS.replace("__ROWS__", json.dumps(rows))
              .replace("__SOURCES__", json.dumps(sources)))
        _log(f"xyz suggest: {len(sources['ckpt'])} checkpoint(s), "
             f"{len(sources['lora'])} LoRA, {len(sources['wc'])} wildcard(s)", mod="xyz")
        return "<script>" + js + "</script>"
    except Exception as e:
        _log(f"xyz suggest init failed ({e}); disabled", mod="xyz")
        return None


def _ui_head():
    """Concatenates the <script> tags injected into the <head> (tag autocomplete + the XYZ
    suggest)."""
    parts = [h for h in (_tagac_head(), _xyz_ac_head()) if h]
    return "".join(parts) or None


# JS injected on load: forces the dark theme, a style preview on hover, and a
# full-screen lightbox when the render is clicked. __MAP__ = {style_name: thumbnail_url}.
def _parse_a1111_params(text):
    """Parse le format A1111/Civitai (chunk PNG 'parameters'):
        <prompt>\\nNegative prompt: <neg>\\nSteps: N, Sampler: ..., Seed: N, Size: WxH, Model: ...
    Returns a dict {prompt, negative, seed, steps, guidance, sampler, size, model}."""
    def _int(v):
        try:
            return int(str(v).strip())
        except Exception:
            return None

    def _float(v):
        try:
            return float(str(v).strip())
        except Exception:
            return None

    out = {}
    t = (text or "").replace("\r", "")
    neg_i = t.find("Negative prompt:")
    steps_i = t.find("\nSteps:")
    if neg_i >= 0:
        out["prompt"] = t[:neg_i].strip()
        rest = t[neg_i + len("Negative prompt:"):]
        s2 = rest.find("\nSteps:")
        out["negative"] = (rest[:s2] if s2 >= 0 else rest).strip()
        params = rest[s2:].strip() if s2 >= 0 else ""
    else:
        out["prompt"] = (t[:steps_i] if steps_i >= 0 else t).strip()
        out["negative"] = ""
        params = t[steps_i:].strip() if steps_i >= 0 else ""
    for part in params.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        k, v = k.strip().lower(), v.strip()
        if k == "seed":
            out["seed"] = _int(v)
        elif k == "steps":
            out["steps"] = _int(v)
        elif k in ("cfg scale", "guidance", "cfg"):
            out["guidance"] = _float(v)
        elif k == "sampler":
            out["sampler"] = v
        elif k == "size":
            out["size"] = v
        elif k == "model":
            out["model"] = v
    return out


def _ui_read_meta(path, check_wm=False):
    """PNG Info: reads the prompt + the parameters embedded in an image (crispz JSON,
    A1111/Civitai 'parameters', ComfyUI, or EXIF) + a Provenance section (the C2PA
    manifest automatically; the TrustMark watermark only when check_wm — ~4s on the first
    call). Returns (markdown, the parsed dict)."""
    empty = "*Upload an image to read its embedded prompt & parameters.*"
    if not path or not os.path.isfile(path):
        return empty, {}
    import cz_provenance
    prov = cz_provenance.provenance_markdown(path, check_wm=check_wm)
    meta = dict(_read_image_meta(path) or {})   # sidecar + chunk 'crispz' + EXIF
    scheme = "crispz" if meta.get("prompt") else None
    if not meta.get("prompt"):
        try:
            with Image.open(path) as im:
                info = im.info or {}
        except Exception:
            info = {}
        if info.get("parameters"):              # A1111 / Civitai
            meta.update(_parse_a1111_params(info["parameters"]))
            scheme = "a1111"
        elif info.get("prompt"):                # ComfyUI (workflow json, brut)
            meta["prompt"] = str(info.get("prompt"))[:2000]
            scheme = "comfyui"
    if not meta.get("prompt") and not meta.get("negative"):
        return "*No embedded prompt/metadata found in this image.*\n\n" + prov, {}
    lines = [f"*Detected scheme: **{scheme or 'unknown'}***"]
    if meta.get("prompt"):
        lines.append(f"**Prompt**\n\n{meta['prompt']}")
    if meta.get("negative"):
        lines.append(f"**Negative**\n\n{meta['negative']}")
    kv = [f"{k}: {meta[k]}" for k in ("seed", "steps", "guidance", "sampler", "size", "model", "mode")
          if meta.get(k) not in (None, "")]
    if kv:
        lines.append("**Params** — " + "  ·  ".join(kv))
    lines.append(prov)
    return "\n\n".join(lines), meta


def _ui_meta_apply_all(m):
    """PNG Info: applies ALL the parameters embedded in the image — prompt, negative,
    seed, steps, CFG, size, sampler/schedule (the equivalent of Fooocus' full load). The
    sampler: the crispz 'euler/sgm_uniform' format is recognised as is, and the A1111 names
    ('Euler a', 'DPM++ 2M Karras'...) are mapped through cz_civitai.map_sampler_name."""
    m = m or {}
    applied = []

    def _upd(key, cast, label=None, bound=None):
        v = m.get(key)
        if v in (None, ""):
            return gr.update()
        try:
            v = cast(v)
        except (TypeError, ValueError):
            return gr.update()
        # An A1111/Civitai image carries CFG 12 or 50 steps as a matter of course. Writing
        # that into a slider does not fail here: gradio validates on preprocess, so the
        # NEXT Generate dies on "Value 12 is greater than maximum value 8.0" with nothing
        # pointing back at this import. Clamp, and say so.
        v, note = _clamp_ui(bound or key, v)
        txt = (f"{label or key}={v}" if not isinstance(v, str) or len(v) < 40
               else f"{label or key}=…")
        applied.append(txt + (f" (clamped: {note})" if note else ""))
        return gr.update(value=v)

    p_u = _upd("prompt", str)
    n_u = _upd("negative", str)
    sd_u = _upd("seed", int)
    st_u = _upd("steps", int, bound="gen_steps")
    g_u = _upd("guidance", float, "CFG")
    w_u = h_u = gr.update()
    sz = str(m.get("size") or "")
    if "x" in sz:
        try:
            w, h = (int(x) for x in sz.lower().split("x")[:2])
            w, nw = _clamp_ui("width", w)
            h, nh = _clamp_ui("height", h)
            w_u, h_u = gr.update(value=w), gr.update(value=h)
            applied.append(f"size={w}x{h}" + (" (clamped)" if nw or nh else ""))
        except (TypeError, ValueError):
            pass
    samp_u = sched_u = gr.update()
    s = str(m.get("sampler") or "").strip()
    if s:
        if "/" in s:                       # format crispz "sampler/schedule"
            a, b = (x.strip().lower() for x in s.split("/", 1))
            if a in cz_pipeline.SAMPLER_CHOICES:
                samp_u = gr.update(value=a)
                applied.append(f"sampler={a}")
            sched = cz_pipeline._norm_schedule(b, default=None)
            if sched:
                sched_u = gr.update(value=sched)
                applied.append(f"schedule={sched}")
        else:                              # nom A1111/CivitAI ("Euler a", "DPM++ ...")
            import cz_civitai
            sa, sc = cz_civitai.map_sampler_name(s)
            if sa:
                samp_u = gr.update(value=sa)
                applied.append(f"sampler={s}→{sa}")
            elif s:
                applied.append(f"sampler={s} (no equivalent, kept current)")
            if sc:
                sched_u = gr.update(value=sc)
                applied.append(f"schedule={sc}")
    status = ("✅ **Applied:** " + ", ".join(applied)) if applied \
        else "*No applicable parameters in this image.*"
    return status, p_u, n_u, sd_u, st_u, g_u, w_u, h_u, samp_u, sched_u


# ============================ Presets (Fooocus-style) =========================
# A preset = a bundle of settings (prompt, styles, size, steps/CFG, sampler, checkpoint,
# transformer, LoRAs) saved as JSON in presets/. Load / create / update / delete from the
# Settings tab.
_PRESETS_DIR = os.path.join(HERE, "presets")
_PRESET_KEYS = ["prompt", "negative", "styles", "width", "height", "steps", "guidance",
                "sampler", "schedule", "image_number", "checkpoint", "transformer"]


def _preset_sanitize(name):
    n = "".join(c for c in (name or "") if c.isalnum() or c in " -_").strip()
    return n or "preset"


def list_presets():
    try:
        return sorted(f[:-5] for f in os.listdir(_PRESETS_DIR) if f.lower().endswith(".json"))
    except Exception:
        return []


def _load_preset_file(name):
    try:
        with open(os.path.join(_PRESETS_DIR, _preset_sanitize(name) + ".json"), encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _ensure_model_presets(checkpoints):
    """Creates a 'basic' preset presets/<stem>.json for every LOCAL loadable checkpoint
    (from list_checkpoints) that does not have one yet. steps/CFG are deduced by
    profile_for_model (as when a model is selected), the rest = the config's defaults.
    NEVER modifies an existing preset. Returns the number of presets created.
    Called at startup and on every refresh/filtering of the checkpoints."""
    created = 0
    try:
        existing = set(list_presets())
    except Exception:
        existing = set()
    for f in checkpoints or []:
        # Ignores the HF base repos (Tongyi-MAI/...): those are not local files. A model
        # filed in a subfolder ('ZIB/model.safetensors') gets a preset named after the
        # file alone.
        if (not isinstance(f, str) or f in ZIMAGE_BASE_REPOS
                or not f.lower().endswith(cz_pipeline._CHECKPOINT_EXTS)):
            continue
        name = _preset_sanitize(os.path.splitext(os.path.basename(f))[0])
        if name in existing:
            continue
        steps, g = profile_for_model(os.path.basename(f))
        data = {
            "prompt": "",
            "negative": CONFIG.get("default_negative_prompt", "") or "",
            "styles": list(CONFIG.get("default_styles", []) or []),
            "width": int(CONFIG.get("default_width", 1024)),
            "height": int(CONFIG.get("default_height", 1024)),
            "steps": steps, "guidance": g,
            "sampler": (CONFIG.get("default_sampler") or "euler").strip().lower(),
            "schedule": (CONFIG.get("default_schedule") or "sgm_uniform").strip().lower(),
            "image_number": int(CONFIG.get("default_image_number", 1)),
            "checkpoint": f, "transformer": "", "loras": [],
        }
        try:
            os.makedirs(_PRESETS_DIR, exist_ok=True)
            with open(os.path.join(_PRESETS_DIR, name + ".json"), "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            existing.add(name)
            created += 1
        except Exception as e:
            _dbg(f"auto-preset failed for {f}: {e}")
    if created:
        _log(f"presets: auto-created {created} basic model preset(s)")
    return created


def _ui_preset_save(name, *vals):
    """Saves the current state under 'name'. vals = the scalars (_PRESET_KEYS) + lora_dds
    + lora_lws."""
    name = _preset_sanitize(name)
    nk = len(_PRESET_KEYS)
    scalars, lora_vals = vals[:nk], vals[nk:]
    half = len(lora_vals) // 2
    dds, lws = lora_vals[:half], lora_vals[half:]
    data = {k: v for k, v in zip(_PRESET_KEYS, scalars)}
    data["loras"] = [[dds[i], float(lws[i])] for i in range(half)
                     if dds[i] and dds[i] not in ("None", "none", "")]
    try:
        os.makedirs(_PRESETS_DIR, exist_ok=True)
        with open(os.path.join(_PRESETS_DIR, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        return gr.update(), f"Save failed: {e}"
    return gr.update(choices=list_presets(), value=name), f"Preset '{name}' saved."


def _ui_preset_load(name):
    """Returns the gr.update for every component (the scalars + 10 LoRA dds + 10 weights)."""
    data = _load_preset_file(name)
    # Same trap as PNG Info: a preset written by hand, or saved by a build whose slider had
    # another range, would only blow up on the next Generate (gradio validates a slider on
    # preprocess, not on write). _PRESET_KEYS names 'steps' what the UI calls gen_steps.
    _bound = {"steps": "gen_steps"}
    scal = [gr.update(value=_clamp_ui(_bound.get(k, k), data[k])[0]) if k in data
            else gr.update() for k in _PRESET_KEYS]
    loras = data.get("loras", []) or []
    dd_up = [gr.update(value=(loras[i][0] if i < len(loras) else "None")) for i in range(MAX_LORA_SLOTS)]
    w_up = [gr.update(value=(float(loras[i][1]) if i < len(loras) else float(cz_pipeline.LORA_WEIGHT)))
            for i in range(MAX_LORA_SLOTS)]
    return scal + dd_up + w_up


def _ui_preset_delete(name):
    try:
        p = os.path.join(_PRESETS_DIR, _preset_sanitize(name) + ".json")
        if os.path.isfile(p):
            os.remove(p)
    except Exception as e:
        return gr.update(), f"Delete failed: {e}"
    return gr.update(choices=list_presets(), value=None), f"Deleted '{_preset_sanitize(name)}'."


def _ui_apply_ckpt_silent(name):
    """Applies the checkpoint WITHOUT touching steps/guidance (the preset has already set
    them)."""
    try:
        return _apply_checkpoint(name)[0]
    except Exception as e:
        return f"Checkpoint apply failed: {e}"


def _ui_apply_transformer_silent(repo):
    if not (repo or "").strip():
        return gr.update()
    try:
        return _apply_transformer_repo(repo)[0]
    except Exception as e:
        return f"Transformer apply failed: {e}"


# ----------------------------------------------------------------------------
# The Comic tab (cz_comic): a comic project, panel-by-panel generation, lettering,
# exports. Stateless on the UI side: every action reloads project.json from the folder ->
# robust to manual edits of the file and to simultaneous work from the CLI.
# ----------------------------------------------------------------------------
COMIC_ENABLED = bool((CONFIG.get("comic") or {}).get("enabled", True))
try:
    import cz_comic as _czc
    cz_comic_layouts = _czc.layout_names()
    cz_comic_bubbles = _czc.BUBBLE_STYLES
    cz_comic_roles = _czc.PAGE_ROLES
except Exception:                       # module missing: the panel stays inert
    cz_comic_layouts, cz_comic_bubbles = ["4-grid"], ("round",)
    cz_comic_roles = ("cover", "title", "story", "back")


def _comic_dir(d):
    d = (d or "").strip() or "comics/my-comic"
    return d if os.path.isabs(d) else os.path.join(HERE, d)


def _comic_ids(project):
    import cz_comic
    return [f"{c['id']}.{pg['id']}.{pn['id']}"
            for c, pg, pn, _ in cz_comic.iter_panels(project)]


def _comic_pages_gallery(project, d):
    import cz_comic
    out = []
    for ch in project["chapters"]:
        for pg in ch["pages"]:
            p = cz_comic.page_path(d, ch["id"], pg["id"])
            if os.path.isfile(p):
                out.append(p)
    return out


def _comic_load(dir_txt):
    import cz_comic
    d = _comic_dir(dir_txt)
    try:
        project = cz_comic.load_project(d)
    except Exception as e:
        return (f"⚠️ No project here: {e}", gr.update(choices=[], value=None), [])
    ids = _comic_ids(project)
    n_img = sum(1 for _, _, pn, _ in cz_comic.iter_panels(project)
                if pn.get("image") and os.path.isfile(pn["image"]))
    md = (f"**{project['name']}** — {len(project['chapters'])} chapter(s), "
          f"{len(ids)} panel(s), {n_img} rendered. Casting: "
          f"{', '.join(project.get('casting') or {}) or '(empty — edit project.json)'}")
    return md, gr.update(choices=ids, value=(ids[0] if ids else None)), \
        _comic_pages_gallery(project, d)


def _comic_new(dir_txt):
    import cz_comic
    d = _comic_dir(dir_txt)
    if os.path.isfile(cz_comic.project_json_path(d)):
        return ("⚠️ project.json already exists here — loaded instead.",) + \
            _comic_load(dir_txt)[1:]
    project = cz_comic.new_project(os.path.basename(d) or "My comic",
                                   page="A4 300dpi")
    ch = cz_comic.add_chapter(project, "Chapter 1")
    cz_comic.add_page(project, ch["id"], "4-grid")
    cz_comic.save_project(project, d)
    md, dd, gal = _comic_load(dir_txt)
    return "✨ Project created. " + md, dd, gal


def _comic_fmt_dialogue(dlg):
    lines = []
    for x in dlg or []:
        k, t, s = x.get("kind", "speech"), x.get("text", ""), x.get("speaker", "")
        if k == "caption":
            lines.append(f"CAP: {t}")
        elif k == "sfx":
            lines.append(f"SFX: {t}")
        elif k == "thought":
            lines.append(f"{s} (think): {t}")
        else:
            lines.append(f"{s}: {t}")
    return "\n".join(lines)


def _comic_find(project, pnid):
    import cz_comic
    cid, pid, pnid2 = (pnid or "..").split(".")
    return cz_comic.find_panel(project, cid, pid, pnid2)


def _comic_pick(dir_txt, pnid):
    import cz_comic
    if not pnid:
        return "", ""
    try:
        panel = _comic_find(cz_comic.load_project(_comic_dir(dir_txt)), pnid)
    except Exception:
        return "", ""
    return panel.get("text") or "", _comic_fmt_dialogue(panel.get("dialogue"))


def _comic_save_panel(dir_txt, pnid, text, dialogue):
    import cz_comic
    d = _comic_dir(dir_txt)
    if not pnid:
        return "⚠️ Pick a panel first."
    project = cz_comic.load_project(d)
    panel = _comic_find(project, pnid)
    panel["text"] = (text or "").strip()
    panel["dialogue"] = cz_comic.parse_dialogue(dialogue)
    cz_comic.save_project(project, d)
    unknown = cz_comic.resolve_casting(panel["text"],
                                       project.get("casting"))["unknown"]
    warn = f"  ⚠️ unknown casting: {', '.join(unknown)}" if unknown else ""
    return f"💾 {pnid} saved ({len(panel['dialogue'])} balloon(s)).{warn}"


def _comic_engine_spec(spec):
    """The panels' engine: the cast's LoRAs hot-swapped + txt2img at the CURRENT UI
    settings (the checkpoint/sampler/steps of the moment)."""
    slots = []
    for s in spec.get("loras") or []:
        head, _, tail = str(s).rpartition(":")
        try:
            slots.append((head, float(tail)))
        except ValueError:
            slots.append((str(s), cz_pipeline.LORA_WEIGHT))
    cz_pipeline.set_loras(slots)
    img, _t = txt2img_run(spec["prompt"], spec["width"], spec["height"],
                          int(CONFIG.get("default_gen_steps", 8)), spec["seed"],
                          spec["negative"])
    return img


def _comic_generate(dir_txt, pnid, only_missing):
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    only = None if only_missing else ([pnid] if pnid else None)
    if not only_missing and not pnid:
        return "⚠️ Pick a panel first.", []
    done = cz_comic.render_project(project, d, _comic_engine_spec, only=only,
                                   force=not only_missing)
    if not done:
        return "Nothing to render (all panels have images).", []
    imgs = [pn.get("image") for _c, _p, pn, _i in cz_comic.iter_panels(project)
            if pn.get("image") and os.path.isfile(pn.get("image"))]
    return f"🎨 {len(done)} panel(s) rendered: {', '.join(done)}", imgs


def _comic_face_detector():
    """The face detector for the lettering (insightface, the face detailer's one).
    None when it is unavailable -> a v1 placement with no forbidden areas."""
    try:
        from cz_face import detect_faces_full
    except Exception:
        return None

    def det(img):
        try:
            return detect_faces_full(img)
        except Exception as e:
            _log(f"[comic] face detection skipped: {e}")
            return []
    return det


def _comic_char_embeddings(project, project_dir):
    """{name_lower: embedding} of the cast's characters that have a reference portrait on
    disk (the first existing path of refs[], relative to the project).
    Serves the speaker->face RECOGNITION of the lettering. None when there is nothing."""
    try:
        from cz_face import ref_embedding
    except Exception:
        return None
    out = {}
    for name, char in (project.get("casting") or {}).items():
        for r in char.get("refs") or []:
            # refs are stored as POSIX ('refs/lea.png'): we re-split them so that the
            # path works under Windows just as well as under Linux/macOS.
            p = r if os.path.isabs(r) else os.path.join(project_dir,
                                                        *str(r).replace("\\", "/").split("/"))
            if os.path.isfile(p):
                try:
                    emb = ref_embedding(p)
                except Exception:
                    emb = None
                if emb:
                    out[name.strip().lower()] = emb
                    break
    return out or None


def _comic_compose(dir_txt, letter=True):
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    fd = _comic_face_detector() if letter else None
    emb = _comic_char_embeddings(project, d) if fd else None
    # compose_book = the publication order (covers, chapters, back last)
    # + the folio of the 'story' pages when page_numbers is active in the project.
    paths = cz_comic.compose_book(project, d, letter=letter,
                                  face_detector=fd, char_embeddings=emb)
    return f"🧩 {len(paths)} page(s) composed (lettering {'on' if letter else 'off'}).", paths


def _comic_export(dir_txt, fmt):
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    _msg, paths = _comic_compose(dir_txt)
    if not paths:
        return "⚠️ Nothing to export (no composed page).", []
    dpi = int(cz_comic.page_size(project.get("page")).get("dpi", 300))
    if fmt == "pdf":
        out = cz_comic.export_pdf([Image.open(x) for x in paths],
                                  os.path.join(d, "book.pdf"), dpi=dpi)
    else:
        out = cz_comic.export_cbz(paths, os.path.join(d, "book.cbz"))
    return f"📦 exported: {out}", paths



def _comic_pages_choices(project):
    """['ch01.p01 (splash, cover)', 'ch01.p02 (4-grid)', ...]."""
    out = []
    for ch in project["chapters"]:
        for pg in ch["pages"]:
            role = pg.get("role", "story")
            tag = f", {role}" if role != "story" else ""
            out.append(f"{ch['id']}.{pg['id']} ({pg['layout']}{tag})")
    return out


def _comic_chapter_choices(project):
    return [f"{ch['id']} — {ch.get('name') or 'Chapter'}"
            for ch in project["chapters"]]


def _comic_add_chapter(dir_txt, name, synopsis):
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    ch = cz_comic.add_chapter(project, (name or "").strip() or "Chapter",
                              (synopsis or "").strip())
    cz_comic.save_project(project, d)
    return (f"➕ chapter {ch['id']} '{ch['name']}' added — add its pages from "
            f"Pages & layouts.",
            gr.update(choices=_comic_chapter_choices(project),
                      value=f"{ch['id']} — {ch['name']}"))


def _comic_set_role(dir_txt, page_label, role):
    """A plate's role in the book: cover at the head of the album, back at the tail,
    title = a chapter's flyleaf (never folioed)."""
    import cz_comic
    d = _comic_dir(dir_txt)
    cid, pid = _comic_page_ids(page_label)
    if not cid:
        return "⚠️ Pick a page first.", gr.update()
    project = cz_comic.load_project(d)
    try:
        cz_comic.set_page_role(project, cid, pid, role)
    except (ValueError, KeyError) as e:
        return f"⚠️ {e}", gr.update()
    cz_comic.save_project(project, d)
    pg = cz_comic.find_page(project, cid, pid)
    return (f"🏷 {cid}.{pid} role -> {role} (book order: covers first, back "
            f"pages last, 'story' pages get the folio).",
            gr.update(choices=_comic_pages_choices(project),
                      value=f"{cid}.{pid} ({pg['layout']}"
                            f"{', ' + role if role != 'story' else ''})"))


def _comic_page_ids(label):
    """'ch01.p02 (4-grid)' -> ('ch01', 'p02')."""
    head = (label or "").split(" ")[0]
    parts = head.split(".")
    return (parts[0], parts[1]) if len(parts) >= 2 else (None, None)


def _comic_add_page(dir_txt, layout, chapter_label, role="story"):
    """Adds a plate to the selected chapter (or to the first one), with a role in the book
    (cover / title / story / back)."""
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    cid = (chapter_label or "").split(" ")[0] or project["chapters"][0]["id"]
    if cid not in [c["id"] for c in project["chapters"]]:
        cid = project["chapters"][0]["id"]
    try:
        pg = cz_comic.add_page(project, cid, layout or "4-grid",
                               role=role or "story")
    except ValueError as e:
        return f"⚠️ {e}", gr.update(), [], gr.update()
    cz_comic.save_project(project, d)
    md, dd, gal = _comic_load(dir_txt)
    tag = f", {role}" if role and role != "story" else ""
    return (f"➕ page {cid}.{pg['id']} added ({layout}{tag}, "
            f"{len(pg['panels'])} panels). " + md,
            dd, gal, gr.update(choices=_comic_pages_choices(project),
                               value=f"{cid}.{pg['id']} ({pg['layout']}{tag})"))


def _comic_set_layout(dir_txt, page_label, layout):
    """Changes a plate's template. The panels removed (a reduction) are RETURNED by
    set_layout: we do not throw them away silently, we recap them in the status so that
    the lost text is recoverable."""
    import cz_comic
    d = _comic_dir(dir_txt)
    cid, pid = _comic_page_ids(page_label)
    if not cid:
        return ("⚠️ Pick a page first.", gr.update(), [], gr.update())
    project = cz_comic.load_project(d)
    _pg, removed = cz_comic.set_layout(project, cid, pid, layout)
    cz_comic.save_project(project, d)
    md, dd, gal = _comic_load(dir_txt)
    note = ""
    if removed:
        lost = "; ".join(f"{p['id']}: {(p.get('text') or '(empty)')[:40]}"
                         for p in removed)
        note = f"  ⚠️ {len(removed)} panel(s) removed — text was: {lost}"
    return (f"🔲 {cid}.{pid} -> {layout}.{note}  \n" + md, dd, gal,
            gr.update(choices=_comic_pages_choices(project),
                      value=f"{cid}.{pid} ({layout})"))


# ---- casting ----
def _comic_cast_choices(project):
    return sorted(project.get("casting") or {})


def _comic_cast_pick(dir_txt, name):
    import cz_comic
    if not name:
        return "", "character", "", "", ""
    try:
        project = cz_comic.load_project(_comic_dir(dir_txt))
    except Exception:
        return "", "character", "", "", ""
    c = (project.get("casting") or {}).get(name) or {}
    return (c.get("desc", ""), c.get("kind", "character"),
            c.get("negative", ""), ", ".join(c.get("loras") or []),
            ", ".join(c.get("refs") or []))


def _comic_cast_save(dir_txt, name, desc, kind, negative, loras, refs):
    """Creates or updates a cast sheet."""
    import cz_comic
    name = (name or "").strip()
    if not name:
        return "⚠️ Give the character a name (the @Name used in panel texts).", gr.update()
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    try:
        char = cz_comic.new_character(
            desc, refs=[r.strip() for r in (refs or "").split(",") if r.strip()],
            lora=[l.strip() for l in (loras or "").split(",") if l.strip()],
            negative=negative, kind=kind or "character")
    except ValueError as e:
        return f"⚠️ {e}", gr.update()
    project.setdefault("casting", {})[name] = char
    cz_comic.save_project(project, d)
    return (f"💾 casting '{name}' saved ({kind}). Use @{name} in panel texts.",
            gr.update(choices=_comic_cast_choices(project), value=name))


def _comic_cast_delete(dir_txt, name):
    import cz_comic
    if not name:
        return "⚠️ Pick a casting entry first.", gr.update()
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    project.get("casting", {}).pop(name, None)
    cz_comic.save_project(project, d)
    return (f"🗑 casting '{name}' removed (panel texts still mention @{name}).",
            gr.update(choices=_comic_cast_choices(project), value=None))


def _comic_sheet(dir_txt, name):
    """Generates a sheet's REFERENCE PORTRAIT and saves it in refs[0]: it is the one that
    then serves to recognise the speaker at lettering time."""
    import cz_comic
    if not name:
        return "⚠️ Pick a casting entry first.", []
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    char = (project.get("casting") or {}).get(name)
    if not char:
        return f"⚠️ '{name}' is not in the casting.", []
    prompt, negative = cz_comic.sheet_prompt(char, project.get("style"))
    img, _t = txt2img_run(prompt, 1024, 1024,
                          int(CONFIG.get("default_gen_steps", 8)), -1, negative)
    # A POSIX path in the project.json: it has to stay readable if the project
    # is opened elsewhere (Linux/macOS) or shared. os.path.join would put a
    # Windows backslash, which is not a separator outside Windows.
    rel = f"refs/{name.lower()}.png"
    dst = os.path.join(d, *rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    img.save(dst)
    refs = [r for r in (char.get("refs") or []) if r != rel]
    char["refs"] = [rel] + refs               # le portrait passe en tete
    cz_comic.save_project(project, d)
    return (f"🪪 reference sheet for '{name}' -> {rel} (used to recognize the "
            f"speaker when lettering).", [dst])


# ---- style & page ----
def _comic_style_pick(dir_txt):
    import cz_comic
    try:
        project = cz_comic.load_project(_comic_dir(dir_txt))
    except Exception:
        return "", "", "round", 2480, 3508, 96, 48, "#ffffff", 0
    st = project.get("style") or {}
    pg = cz_comic.page_size(project.get("page"))
    return (st.get("prompt_suffix", ""), st.get("negative", ""),
            st.get("bubble", "round"), pg["width"], pg["height"],
            pg["margin"], pg["gutter"], pg["background"], pg.get("border", 0))


def _comic_style_save(dir_txt, suffix, negative, bubble, w, h, margin, gutter,
                      background, border):
    import cz_comic
    d = _comic_dir(dir_txt)
    project = cz_comic.load_project(d)
    st = project.setdefault("style", {})
    st["prompt_suffix"] = (suffix or "").strip()
    st["negative"] = (negative or "").strip()
    st["bubble"] = bubble or "round"
    pg = dict(cz_comic.page_size(project.get("page")))
    pg.update({"width": int(w), "height": int(h), "margin": int(margin),
               "gutter": int(gutter), "background": background or "#ffffff",
               "border": int(border)})
    try:                       # a guard rail: impossible margins/gutters
        cz_comic.panel_rects(cz_comic.layout_cells("9-grid"), pg["width"],
                             pg["height"], pg["margin"], pg["gutter"])
    except ValueError as e:
        return f"⚠️ page rejected: {e}"
    project["page"] = pg
    cz_comic.save_project(project, d)
    return (f"💾 style + page saved ({pg['width']}x{pg['height']}, bubble "
            f"{st['bubble']}). Applies to the NEXT generate/compose.")


def _comic_refresh_editors(dir_txt):
    """Fills the editors (pages, cast, style & page) after Load/New.
    Stateless like the rest of the panel: everything is re-read from the project.json."""
    import cz_comic
    try:
        project = cz_comic.load_project(_comic_dir(dir_txt))
    except Exception:
        return (gr.update(choices=[], value=None), gr.update(choices=[], value=None),
                gr.update(choices=[], value=None),
                "", "", "round", 2480, 3508, 96, 48, "#ffffff", 0)
    pages = _comic_pages_choices(project)
    cast = _comic_cast_choices(project)
    chapters = _comic_chapter_choices(project)
    st = _comic_style_pick(dir_txt)
    return (gr.update(choices=pages, value=(pages[0] if pages else None)),
            gr.update(choices=cast, value=(cast[0] if cast else None)),
            gr.update(choices=chapters, value=(chapters[0] if chapters else None)),
            *st)


def _api_cli_caps():
    """The api_name='cli_caps' endpoint (the family CLI protocol, cz_protocol/czp):
    lets czp and the other tools know WHO is running here."""
    import cz_protocol
    return json.dumps(cz_protocol.caps_dict(), ensure_ascii=False)


def _api_cli_gen(spec_json):
    """The api_name='cli_gen' endpoint: one generation driven by a JSON spec
    (CLI protocol v1). Goes through the app's queue -> serialised with the user's own
    generations, with the model already warm."""
    import cz_protocol
    return json.dumps(cz_protocol.handle_gen_json(spec_json),
                      ensure_ascii=False)


def _api_cli_upscale(spec_json):
    """The api_name='cli_upscale' endpoint: an ESRGAN + refine upscale of an image
    (CLI protocol v1, the upscale op) - the family's print output."""
    import cz_protocol
    return json.dumps(cz_protocol.handle_upscale_json(spec_json),
                      ensure_ascii=False)


def _api_cli_edit(spec_json):
    """Endpoint api_name='cli_edit': image + instruction -> image via le
    pipeline omni/edit (protocole CLI v1, op edit)."""
    import cz_protocol
    return json.dumps(cz_protocol.handle_edit_json(spec_json),
                      ensure_ascii=False)


def _api_cli_inpaint(spec_json):
    """Endpoint api_name='cli_inpaint': image + masque + prompt -> image
    (zone blanche redessinee, protocole CLI v1, op inpaint)."""
    import cz_protocol
    return json.dumps(cz_protocol.handle_inpaint_json(spec_json),
                      ensure_ascii=False)


def _api_cli_faces(img_b64):
    """api_name='cli_faces': face-detection service for the family (boxes,
    mouths, embeddings from a base64 PNG/JPEG). Lets torch-free callers
    (comics2crispz) letter with the SAME face-aware placement as the app:
    bubbles avoid faces, tails aim at the speaker's mouth."""
    import base64
    import io
    try:
        from cz_face import detect_faces_full
        img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
        faces = []
        for f in detect_faces_full(img) or []:
            faces.append({
                "box": [int(v) for v in f["box"]],
                "mouth": ([int(f["mouth"][0]), int(f["mouth"][1])]
                          if f.get("mouth") else None),
                "embedding": ([float(x) for x in f["embedding"]]
                              if f.get("embedding") else None)})
        return json.dumps({"ok": True, "faces": faces})
    except Exception as e:
        return json.dumps({"ok": False,
                           "error": f"{type(e).__name__}: {e}"})


def _comic_studio_open(dir_txt):
    """The 🎬 Comic Studio button: writes studio.html into the project's folder and
    returns (status, url) — the tab opens through the same window.open as the
    Asset Browser. The folder is added to the allowed_paths on the fly so that
    Gradio serves the page and the project's images."""
    import cz_comicstudio
    d = _comic_dir(dir_txt)
    if not os.path.isfile(os.path.join(d, "project.json")):
        return "⚠️ No project.json here — 📂 Load or ✨ New first.", ""
    _allow_runtime_path(d)
    try:
        path = cz_comicstudio.open_studio(d, (dir_txt or "").strip())
    except Exception as e:
        return f"⚠️ Comic Studio open failed: {e}", ""
    url = "/gradio_api/file=" + os.path.abspath(path).replace("\\", "/")
    return "🎬 Opening Comic Studio in a new tab…", url


def _comic_studio_api(op, dir_txt, payload):
    """The generic endpoint of the Comic Studio SPA (api_name='comic_studio').
    Injects the app's generation engine and face-aware lettering; the folder is
    re-authorised on every call (it survives a restart of the tab)."""
    import cz_comicstudio
    d = _comic_dir(dir_txt)
    _allow_runtime_path(d)
    return cz_comicstudio.studio_api(
        op, d, payload, engine=_comic_engine_spec,
        face_detector_factory=_comic_face_detector,
        char_embeddings_factory=_comic_char_embeddings)


def build_ui():
    models = list_esrgan_models()
    default_model = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else None)

    # A style_name -> thumbnail URL map (served by Gradio) for the hover preview.
    _sample_urls = {}
    for n in STYLES:
        p = _style_sample(n)
        if p:
            _sample_urls[n] = "/gradio_api/file=" + os.path.abspath(p).replace("\\", "/")
    js_full = CZ_JS.replace("__MAP__", json.dumps(_sample_urls))
    # Omni (multi-reference) is only offered when an Omni/Edit model is configured.
    omni_on = bool((cz_pipeline.OMNI_MODEL or "").strip())

    with gr.Blocks(title=f"crispz-studio {APP_VERSION}", theme=gr.themes.Default(), css=FOOOCUS_CSS,
                   js=js_full, head=_ui_head()) as demo:
        # The output folder's gallery opens in a new tab (the Asset Browser), through
        # the button under the preview. No inline gallery panel.
        gallery_url = gr.Textbox(visible=False)
        # An API endpoint (called by the Asset Browser to delete an image)
        del_in = gr.Textbox(visible=False)
        # The folder the SPA is showing: it is served from inside that folder, so it reads
        # it off its own URL. Without it the delete resolved against the STARTUP folder.
        del_dir = gr.Textbox(visible=False)
        del_out = gr.Textbox(visible=False)
        del_btn = gr.Button(visible=False)
        del_btn.click(delete_asset, [del_in, del_dir], del_out, api_name="delete_asset")
        # The CivitAI API endpoint (Asset Browser -> a model's preview/trigger words/examples)
        cf_rel = gr.Textbox(visible=False)
        cf_kind = gr.Textbox(visible=False)
        cf_out = gr.Textbox(visible=False)
        cf_btn = gr.Button(visible=False)
        cf_btn.click(_api_civitai_fetch, [cf_rel, cf_kind], cf_out, api_name="civitai_fetch")
        # Progress endpoint (polled by the Asset Browser during the CivitAI fetch)
        cp_in = gr.Textbox(visible=False)
        cp_out = gr.Textbox(visible=False)
        cp_btn = gr.Button(visible=False)
        cp_btn.click(_api_job_progress, cp_in, cp_out, api_name="job_progress")
        # Batch endpoint (the Asset Browser's 'Fetch all missing' button)
        cfa_in = gr.Textbox(visible=False)
        cfa_out = gr.Textbox(visible=False)
        cfa_btn = gr.Button(visible=False)
        cfa_btn.click(_api_civitai_fetch_all, cfa_in, cfa_out, api_name="civitai_fetch_all")
        # The thumbnail rebuild endpoint (the Asset Browser's 'Rebuild thumbnails' button)
        tr_in = gr.Textbox(visible=False)
        tr_out = gr.Textbox(visible=False)
        tr_btn = gr.Button(visible=False)
        tr_btn.click(_api_thumbs_rebuild, tr_in, tr_out, api_name="thumbs_rebuild")
        # The family CLI protocol endpoints (czp / cz_protocol: caps + gen route to
        # this instance -> a shared queue, a warm model)
        clc_out = gr.Textbox(visible=False)
        clc_btn = gr.Button(visible=False)
        clc_btn.click(_api_cli_caps, None, clc_out, api_name="cli_caps")
        clg_in = gr.Textbox(visible=False)
        clg_out = gr.Textbox(visible=False)
        clg_btn = gr.Button(visible=False)
        clg_btn.click(_api_cli_gen, clg_in, clg_out, api_name="cli_gen")
        clu_in = gr.Textbox(visible=False)
        clu_out = gr.Textbox(visible=False)
        clu_btn = gr.Button(visible=False)
        clu_btn.click(_api_cli_upscale, clu_in, clu_out,
                      api_name="cli_upscale")
        cle_in = gr.Textbox(visible=False)
        cle_out = gr.Textbox(visible=False)
        cle_btn = gr.Button(visible=False)
        cle_btn.click(_api_cli_edit, cle_in, cle_out, api_name="cli_edit")
        cli_in = gr.Textbox(visible=False)
        cli_out = gr.Textbox(visible=False)
        cli_btn = gr.Button(visible=False)
        cli_btn.click(_api_cli_inpaint, cli_in, cli_out,
                      api_name="cli_inpaint")
        clf_in = gr.Textbox(visible=False)
        clf_out = gr.Textbox(visible=False)
        clf_btn = gr.Button(visible=False)
        clf_btn.click(_api_cli_faces, clf_in, clf_out, api_name="cli_faces")
        # The Comic Studio endpoint (the comic SPA: state / save_panel / set_bubble /
        # compose / compose_book / generate — a single endpoint, dispatched in
        # cz_comicstudio)
        if COMIC_ENABLED:
            cs_op = gr.Textbox(visible=False)
            cs_dir = gr.Textbox(visible=False)
            cs_payload = gr.Textbox(visible=False)
            cs_out = gr.Textbox(visible=False)
            cs_btn = gr.Button(visible=False)
            cs_btn.click(_comic_studio_api, [cs_op, cs_dir, cs_payload], cs_out,
                         api_name="comic_studio")

        with gr.Row():
            # ===== Colonne principale (apercu en haut, prompt + Generate, negative, input) =====
            with gr.Column(scale=3):
                # The live preview forms HERE, in the result gallery: the Generate
                # handler is a generator that yields the denoise's frames before the
                # finished images (cf. _with_live_preview). One box, one event.
                out = gr.Gallery(label="Result", elem_id="cz_result", columns=2,
                                 object_fit="contain", preview=True, allow_preview=True,
                                 show_fullscreen_button=True, show_download_button=True)
                # The gallery's native download names the file "image" (a Gradio
                # limitation). This button downloads the REAL file (its real name) of the
                # image clicked.
                result_dl = gr.DownloadButton("⬇ Download (real filename)", size="sm", visible=False)
                report = gr.Markdown(value="*Ready. Type a prompt and press Generate.*")

                history = gr.State([])
                with gr.Accordion("History (this session)", open=False):
                    gr.Markdown("*Renders made in this session (in-memory, not the disk folder). "
                                "Use 'Load output folder' to pull saved files in.*")
                    history_gallery = gr.Gallery(label=None, height=240, columns=6,
                                                 object_fit="cover", show_download_button=True)
                    with gr.Row():
                        load_out_btn = gr.Button("Load output folder", size="sm")
                        clear_hist_btn = gr.Button("Clear history", size="sm")
                        gallery_btn = gr.Button("\U0001F5BC️ Asset Browser", size="sm",
                                                variant="primary")
                gallery_status = gr.Markdown("")

                with gr.Row(equal_height=True):
                    prompt = gr.Textbox(show_label=False, value=CONFIG.get("default_prompt", ""),
                                        placeholder="Type your prompt here...",
                                        elem_id="cz_prompt", lines=2, max_lines=12, scale=4, container=False)
                    btn = gr.Button("Generate", elem_id="cz_generate", scale=1, min_width=150)

                with gr.Row(equal_height=True):
                    negative = gr.Textbox(show_label=False, value=CONFIG.get("default_negative_prompt", ""),
                                          elem_id="cz_neg", lines=1, max_lines=6, container=False, scale=4,
                                          placeholder="Negative prompt - what you do NOT want (needs guidance > 0)")
                    stop_btn = gr.Button("Stop", variant="stop", scale=1, min_width=150)

                with gr.Row():
                    # The txt2img -> upscale chaining (left) + Improve prompt (right), aligned.
                    auto_upscale_cb = gr.Checkbox(
                        value=bool(CONFIG.get("default_auto_upscale", False)), scale=4,
                        label="Upscale after generate — chain each txt2img or Reference (Omni) image "
                              "through the Upscale pipeline (ESRGAN + refine), no manual step")
                    improve_btn = gr.Button("Improve prompt", scale=1, min_width=130,
                                            visible=IMPROVE_ENABLED)
                    improve_dir_btn = gr.Button("✎", scale=0, min_width=44,
                                                visible=IMPROVE_ENABLED,
                                                elem_id="cz_improve_dir")
                    improve_neg_btn = gr.Button("Improve negative", scale=1, min_width=130,
                                                visible=IMPROVE_ENABLED and IMPROVE_NEGATIVE_UI)
                    improve_neg_dir_btn = gr.Button("✎", scale=0, min_width=44,
                                                    visible=IMPROVE_ENABLED and IMPROVE_NEGATIVE_UI,
                                                    elem_id="cz_improve_neg_dir")
                # Improve directives (one call, never saved): the ✎ button unfolds the
                # panel; the plain Improve button keeps its one-click behaviour.
                improve_dir_open = gr.State(False)
                with gr.Row(visible=False) as improve_dir_row:
                    improve_directives = gr.Textbox(
                        show_label=False, lines=2, max_lines=2, scale=4, container=False,
                        placeholder="Directives for this rewrite (prompt), e.g. more cinematic, "
                                    "under 60 words, in French")
                    improve_dir_go = gr.Button("Improve with these directives", scale=1,
                                               min_width=150)
                improve_neg_dir_open = gr.State(False)
                with gr.Row(visible=False) as improve_neg_dir_row:
                    improve_neg_directives = gr.Textbox(
                        show_label=False, lines=2, max_lines=2, scale=4, container=False,
                        placeholder="Directives for this rewrite (negative), e.g. keep it short, "
                                    "no anatomy terms")
                    improve_neg_dir_go = gr.Button("Improve with these directives", scale=1,
                                                   min_width=150)
                with gr.Row():
                    detail_faces_cb = gr.Checkbox(
                        value=cz_detailer.DETAILER_ENABLED,
                        label="🔧 Detail faces — after each render (and upscale), detect faces and "
                              "re-refine each one at high resolution (ADetailer-style)")
                    detail_hands_cb = gr.Checkbox(
                        value=cz_detailer.HAND_ENABLED,
                        label="🖐 Detail hands — same pass on detected hands "
                              "(needs the optional 'ultralytics' package)")
                improve_status = gr.Markdown("")

                if JOB_QUEUE_ENABLED:
                    # A queue restored from disk: a night's queue survives a restart /
                    # a crash (see _q_persist, the job_queue.persist config).
                    _q_restored = _q_load()
                    queue_state = gr.State(_q_restored)
                    with gr.Accordion(
                            f"Job queue{f' ({len(_q_restored)} restored)' if _q_restored else ''}",
                            open=bool(_q_restored)):
                        gr.Markdown("*'+ Queue' snapshots ALL current settings (incl. model, "
                                    "LoRAs, sampler). 'Run queue' executes jobs in order; "
                                    "**Stop** pauses the queue — remaining jobs are kept. "
                                    "The queue is saved to disk and restored at startup.*")
                        with gr.Row():
                            queue_add_btn = gr.Button(f"+ Queue ({len(_q_restored)})",
                                                      size="sm", scale=1, min_width=140)
                            queue_run_btn = gr.Button("Run queue", variant="primary", size="sm",
                                                      scale=1, min_width=140)
                            queue_pause_btn = gr.Button("⏸ Pause", size="sm",
                                                        scale=1, min_width=100)
                        # One clickable row per job (Fooocus-style) instead of a
                        # Markdown list plus a separate "Selected job" dropdown: the list
                        # you read and the thing you pick are the same widget.
                        # Built FROM the restored queue, through the same two helpers
                        # _q_render uses: empty components next to a "(2 restored)" title
                        # and a "+ Queue (2)" button is what a restart used to show.
                        # Tickable, not a radio: Up/Down move everything ticked one step,
                        # and Remove clears the lot in one click instead of ten.
                        queue_sel = gr.CheckboxGroup(_q_choices(_q_restored),
                                                     label="Pending jobs", value=[],
                                                     container=True)
                        queue_md = gr.Markdown(_q_summary(_q_restored))
                        with gr.Row():
                            queue_up_btn = gr.Button("🔼 Up", size="sm", scale=1, min_width=80)
                            queue_down_btn = gr.Button("🔽 Down", size="sm", scale=1, min_width=90)
                            queue_rm_btn = gr.Button("❌ Remove", size="sm", scale=1, min_width=100)
                            queue_clear_btn = gr.Button("🗑 Clear", size="sm", scale=1, min_width=90)

                if XYZ_ENABLED:
                    with gr.Accordion("X/Y/Z grid", open=False):
                        gr.Markdown("*Vary 1–3 parameters (comma-separated values; use quotes to "
                                    "protect commas). Each combo becomes a queued job; when it has "
                                    "run, an annotated contact sheet is saved (one per Z value) and "
                                    "shown in the gallery. Prompt = A/B test of FULL prompts; "
                                    "Prompt S/R: first value = search term, then its replacements. "
                                    "Type 3+ characters for suggestions (checkpoints/LoRAs; "
                                    "__wildcards__ on the Prompt axes).*")
                        _ax = [k for k in _XYZ_AXES]
                        _xyz_rows = []
                        for _axis_lbl, _default in (("X", "Steps"), ("Y", "(none)"), ("Z", "(none)")):
                            with gr.Row():
                                _dd = gr.Dropdown(_ax, value=_default, label=f"{_axis_lbl} axis",
                                                  scale=1,
                                                  elem_id=f"cz_xyz_{_axis_lbl.lower()}_axis")
                                _tb = gr.Textbox(label=f"{_axis_lbl} values", scale=3,
                                                 placeholder=_xyz_suggestions(_default)[1],
                                                 elem_id=f"cz_xyz_{_axis_lbl.lower()}_vals")
                                _sg = (gr.Button("⤵ suggest", size="sm", scale=0, min_width=90)
                                       if XYZ_SUGGEST else None)
                                _xyz_rows.append((_dd, _tb, _sg))
                        (xyz_xa, xyz_xv, xyz_xs), (xyz_ya, xyz_yv, xyz_ys), (xyz_za, xyz_zv, xyz_zs) = _xyz_rows
                        xyz_build_btn = gr.Button("Build grid → queue", variant="primary", size="sm")
                        xyz_status = gr.Markdown("")

                with gr.Row():
                    use_input = gr.Checkbox(value=False, label="Input Image", min_width=160)
                    advanced_cb = gr.Checkbox(value=False, label="Advanced", min_width=160)

                with gr.Group(visible=False) as input_group:
                    input_mode = gr.Radio(
                        ["Upscale / img2img"] + (["Reference (Omni)"] if omni_on else []),
                        value="Upscale / img2img", label="Input mode", visible=omni_on,
                        info="Reference (Omni) = compose from several reference images + prompt.")
                    with gr.Tabs():
                        with gr.Tab("Upscale or img2img"):
                            with gr.Row():
                                inp = _crop_input("Drop image here / click to upload", 300)
                                with gr.Column():
                                    with gr.Row():
                                        do_esrgan_cb = gr.Checkbox(value=True, label="ESRGAN upscale",
                                                                   info="Uncheck = img2img only (no enlargement).")
                                        do_refine_cb = gr.Checkbox(value=bool(CONFIG.get("default_refine", True)),
                                                                   label="Refine (img2img)",
                                                                   info="Uncheck = ESRGAN upscale only (skip the slow diffusion pass).")
                                    refine_first_cb = gr.Checkbox(value=bool(CONFIG.get("default_refine_first", False)),
                                                                  label="Refine before upscale (faster)",
                                                                  info="Refine at native res THEN ESRGAN enlarge "
                                                                       "(~4-16x faster refine; a touch less high-res detail).")
                                    with gr.Row():
                                        vary_subtle_btn = gr.Button("🎲 Vary (subtle)", size="sm")
                                        vary_strong_btn = gr.Button("🎲 Vary (strong)", size="sm")
                                    preset = gr.Dropdown(list(PRESETS), value="Custom", label="Use case preset")
                                    esrgan = gr.Dropdown(models, value=default_model, label="ESRGAN model")
                                    factor = gr.Slider(1.0, 4.0, value=DEFAULT_FACTOR, step=0.5, label="Upscale factor")
                                    denoise = gr.Slider(0.0, 0.8, value=DEFAULT_DENOISE, step=0.01,
                                                        label="Refine denoise (strength) - 0 = skip refine (ESRGAN only)")
                                    refine_steps = gr.Slider(4, 30, value=DEFAULT_STEPS, step=1,
                                                             label="Refine steps (runs at upscaled res -> higher = slower)")
                            with gr.Accordion("\U0001F4C4 Read prompt / metadata from an image (PNG Info)",
                                              open=False):
                                gr.Markdown("*Drop a PNG/JPG to read its embedded prompt & parameters "
                                            "(crispz, A1111/Civitai, or EXIF), then send them to the fields.*")
                                meta_reader = gr.Image(type="filepath", sources=["upload", "clipboard"],
                                                       height=150,
                                                       label="Image to read")
                                input_meta_md = gr.Markdown(
                                    "*Upload an image above to read its prompt & parameters.*")
                                meta_state = gr.State({})
                                with gr.Row():
                                    meta_apply_all_btn = gr.Button("✨ Apply all", size="sm",
                                                                   variant="primary")
                                    meta_to_prompt_btn = gr.Button("→ Send prompt", size="sm",
                                                                   variant="primary")
                                    meta_to_seed_btn = gr.Button("→ Send seed", size="sm")
                                    meta_wm_btn = gr.Button("🔍 Check invisible watermark",
                                                            size="sm")
                            with gr.Accordion("ESRGAN tiling (VRAM)", open=False):
                                tile = gr.Slider(0, 1024, value=DEFAULT_TILE, step=8, label="Tile (0 = off)")
                                overlap = gr.Slider(0, 128, value=DEFAULT_OVERLAP, step=8, label="Overlap")
                            with gr.Accordion("Z-Image tiling (4K+)", open=False):
                                refine_tile = gr.Dropdown(
                                    choices=REFINE_TILE_CHOICES, value=DEFAULT_REFINE_TILE,
                                    label="Diffusion tile (Auto = sized to the output)")
                                refine_overlap = gr.Slider(0, 256, value=DEFAULT_REFINE_OVERLAP, step=16,
                                                           label="Diffusion tile overlap")

                        with gr.Tab("Describe"):
                            describe_img = _crop_input("Image to describe", 280)
                            describe_btn = gr.Button("Describe -> prompt", variant="primary", size="sm")
                            describe_status = gr.Markdown(
                                "*Uses the Ollama vision model and the Describe style set in Advanced > Prompt AI "
                                "(or the caption model if Ollama is off or fails).*")

                        with gr.Tab("Vision Mix"):
                            gr.Markdown("*Vision Mix: a vision model looks at your reference images "
                                        "and an LLM blends them into ONE text prompt (e.g. a person + "
                                        "an outfit + a setting), then Z-Image generates from it. "
                                        "Needs Ollama with a vision model (Advanced > Prompt AI). "
                                        "It mixes ideas/style, not exact pixels.*")
                            with gr.Row():
                                cref1 = _crop_input("Ref 1", 180)
                                cref2 = _crop_input("Ref 2", 180)
                            with gr.Row():
                                cref3 = _crop_input("Ref 3", 180)
                                cref4 = _crop_input("Ref 4", 180)
                            with gr.Row():
                                compose_btn = gr.Button("Vision Mix -> prompt", size="sm")
                                vmix_gen_btn = gr.Button("Vision Mix & Generate", variant="primary",
                                                         size="sm")
                                vmix_dir_btn = gr.Button("\u270e", scale=0, min_width=44,
                                                         size="sm", elem_id="cz_vmix_dir")
                            # Mix directives (one call, never saved): the \u270e button unfolds
                            # the panel; the plain buttons keep their one-click behaviour.
                            vmix_dir_open = gr.State(False)
                            with gr.Row(visible=False) as vmix_dir_row:
                                vmix_directives = gr.Textbox(
                                    show_label=False, lines=2, max_lines=2, scale=4,
                                    container=False,
                                    placeholder="Directives for the merge, e.g. the person "
                                                "from image 1 wears the outfit from image 2, "
                                                "image 3 is only the background")
                                vmix_dir_go = gr.Button("Mix with these directives", scale=1,
                                                        min_width=150, size="sm")
                            compose_status = gr.Markdown(
                                "*Select an Ollama vision model in Advanced > Prompt AI (click Detect), "
                                "then add reference images and run Vision Mix.*",
                                container=True, min_height=48)

                        with gr.Tab("Remove BG"):
                            rembg_img = _crop_input("Image", 280)
                            rembg_btn = gr.Button("Remove background", variant="primary", size="sm")
                            rembg_status = gr.Markdown("*Local (rembg). Output = transparent PNG. "
                                                       "First use downloads the u2net model.*")

                        with gr.Tab("Inpaint / Outpaint"):
                            gr.Markdown("*One editor for everything: **Brush** = inpaint the painted "
                                        "area · **Expand sides** = outpaint Left/Right/Top/Bottom · "
                                        "**Reframe** = new aspect ratio. Steps follow the model "
                                        "(Performance). Describe the result in the prompt.*")
                            edit_mode = gr.Radio(
                                ["Brush (inpaint)", "Expand sides (outpaint)", "Reframe (ratio)"],
                                value="Brush (inpaint)", label="Mode")
                            inpaint_editor = gr.ImageEditor(
                                type="pil", label="Image + mask (paint for Brush mode; click the "
                                                  "brush icon to change its size)",
                                brush=gr.Brush(default_size=25,
                                               colors=["#ffffff", "#ff3b3b", "#3b82f6"],
                                               default_color="#ffffff"),
                                layers=False, transforms=[], height=420)
                            with gr.Group(visible=False) as expand_group:
                                inpaint_outpaint = gr.CheckboxGroup(
                                    choices=["Left", "Right", "Top", "Bottom"], value=[],
                                    label="Sides to expand (~30% each; blurred-edge fill + blend)")
                                center_btn = gr.Button("Center (all sides)", size="sm")
                            with gr.Group(visible=False) as reframe_group:
                                with gr.Row():
                                    reframe_ratio = gr.Dropdown(
                                        ["16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "1:1", "21:9"],
                                        value="16:9", label="Target ratio")
                                    reframe_fit = gr.Radio(
                                        ["Contain (outpaint)", "Cover (crop)"],
                                        value="Contain (outpaint)", label="Fit")
                            edit_autodescribe = gr.Checkbox(
                                value=False, label="Auto-describe center (caption model)",
                                info="Outpaint/Reframe: runs automatically when the prompt is EMPTY. "
                                     "Check it to also prepend a description when you DO have a "
                                     "prompt. Uses the caption model set in Prompt AI (BLIP or Ollama).")
                            edit_strength = gr.Slider(
                                0.3, 1.0, value=0.85, step=0.05, label="Strength",
                                info="Inpaint/outpaint denoise. Outpaint & reframe: ~0.8 keeps the "
                                     "edge colors (best blend), ~1.0 = more new detail.")
                            with gr.Row():
                                edit_harmonize = gr.Checkbox(
                                    value=False, label="Harmonize (final img2img pass)",
                                    info="Light img2img refine over the whole result -> unifies "
                                         "grain/light and removes the 'added zone' look.")
                                edit_harmonize_denoise = gr.Slider(
                                    0.05, 0.5, value=0.2, step=0.05, label="Harmonize denoise")
                            edit_btn = gr.Button("Generate", variant="primary",
                                                 elem_id="cz_edit_generate")
                            inpaint_status = gr.Markdown("")

                        with gr.Tab("Reference (Omni)", visible=omni_on):
                            gr.Markdown("*Compose from up to 4 reference images + a prompt. "
                                        "Set **Input mode = Reference (Omni)** above. "
                                        "Uses width/height/steps/guidance from Settings.*")
                            with gr.Row():
                                omni_check_btn2 = gr.Button("Check Omni model availability", size="sm")
                                omni_status2 = gr.Markdown("")
                            with gr.Row():
                                ref1 = _crop_input("Ref 1", 220)
                                ref2 = _crop_input("Ref 2", 220)
                            with gr.Row():
                                ref3 = _crop_input("Ref 3", 220)
                                ref4 = _crop_input("Ref 4", 220)

                        with gr.Tab("Face Swap"):
                            gr.Markdown("*Post-process: replace the face in the result with this "
                                        "source face. Works on any mode (txt2img / img2img / omni). "
                                        "Needs `insightface` + `onnxruntime-gpu` installed and "
                                        "`faceswap_model_path` (inswapper .onnx) set in config.txt.*")
                            faceswap_src = _crop_input("Source face", 240)
                            faceswap_enable = gr.Checkbox(value=False, label="Apply face swap to result")
                            faceswap_restore_cb = gr.Checkbox(
                                value=cz_face.FACESWAP_RESTORE,
                                label="Restore face - fixes the soft 128px swap",
                                info="Re-synthesises the face at 512. Downloads the enhancer on "
                                     "first use (faceswap_restore_model in config.txt).")
                            faceswap_restore_blend = gr.Slider(0.0, 1.0, value=float(cz_face.FACESWAP_RESTORE_BLEND),
                                                               step=0.05, label="Restore strength")
                            faceswap_restore_status = gr.Markdown("")
                            with gr.Accordion("Blending quality", open=False):
                                gr.Markdown(
                                    "*insightface pastes the swapped face through a plain "
                                    "**rectangle**, so anything in front of the face (a hand, "
                                    "food, a mic) gets painted over. These masks fix that.*")
                                faceswap_occlusion_cb = gr.Checkbox(
                                    value=cz_face.FACESWAP_OCCLUSION,
                                    label="Occlusion mask (XSeg) - keeps objects in front of the face",
                                    info="The single most important setting for scenes where "
                                         "something touches the face. Downloads dfl_xseg.onnx.")
                                faceswap_regions_cb = gr.Checkbox(
                                    value=cz_face.FACESWAP_REGIONS,
                                    label="Face-region mask (BiSeNet) - no bleed onto hair or neck",
                                    info="Restricts the swap to skin/eyes/nose/mouth. "
                                         "Downloads bisenet_resnet_34.onnx.")
                                faceswap_color_cb = gr.Checkbox(
                                    value=cz_face.FACESWAP_COLOR_MATCH,
                                    label="Colour match - aligns skin tone and exposure")
                                faceswap_restore_model = gr.Radio(
                                    ["codeformer", "gfpgan"], value=cz_face._restore_kind(),
                                    label="Enhancer",
                                    info="CodeFormer recovers more detail on a heavily degraded "
                                         "(128px) swap; GFPGAN is lighter.")
                                faceswap_fidelity = gr.Slider(
                                    0.0, 1.0, value=float(cz_face.FACESWAP_RESTORE_FIDELITY),
                                    step=0.05, label="CodeFormer fidelity",
                                    info="0 = maximum detail (more generative), "
                                         "1 = maximum fidelity to the swap. Ignored by GFPGAN.")
                                faceswap_quality_status = gr.Markdown("")

                with gr.Accordion("🎞 Comic (comic book projects)", open=False,
                         visible=COMIC_ENABLED):
                    gr.Markdown(
                        "*Comic project (`cz_comic`). Panels render with the "
                        "CURRENT model/sampler settings. Casting/style live in "
                        "`project.json` (`@Name` in panel texts). CLI: "
                        "`--comic <dir> --comic-render --comic-export pdf`.*")
                    with gr.Row():
                        comic_dir_tb = gr.Textbox(value="comics/my-comic",
                                                  label="Project folder", scale=3)
                        comic_load_btn = gr.Button("📂 Load", size="sm")
                        comic_new_btn = gr.Button("✨ New", size="sm")
                        comic_studio_btn = gr.Button("🎬 Comic Studio", size="sm",
                                                     variant="primary")
                    comic_status = gr.Markdown("*No project loaded.*")
                    comic_panel_dd = gr.Dropdown([], label="Panel (chapter.page.panel)")
                    comic_text_tb = gr.Textbox(lines=2, label="Panel text (@Name casting)")
                    comic_dlg_tb = gr.Textbox(
                        lines=3, label="Dialogue — one per line",
                        placeholder="Kira: Let's move.\nRook (think): Too late.\nRook (angular): The case stays.\nCAP: Three hours earlier.\nSFX: KRAK")
                    with gr.Row():
                        comic_save_btn = gr.Button("💾 Save panel", size="sm")
                        comic_gen_btn = gr.Button("🎨 Generate panel", size="sm",
                                                  variant="primary")
                        comic_missing_btn = gr.Button("🎨 Generate missing", size="sm")
                    with gr.Row():
                        comic_compose_btn = gr.Button("🧩 Compose pages", size="sm")
                        comic_pdf_btn = gr.Button("📄 Export PDF", size="sm")
                        comic_cbz_btn = gr.Button("📦 Export CBZ", size="sm")
                    comic_gallery = gr.Gallery(label="Panels / pages", columns=3,
                                               height=420)
                    with gr.Accordion("📐 Chapters, pages & layouts", open=False):
                        with gr.Row():
                            comic_chapter_dd = gr.Dropdown([], label="Chapter",
                                                           scale=2)
                            comic_chname_tb = gr.Textbox(
                                label="New chapter (name — synopsis optional below)",
                                scale=2)
                            comic_addch_btn = gr.Button("➕ Add chapter", size="sm",
                                                        scale=1)
                        comic_chsyn_tb = gr.Textbox(label="Synopsis", lines=1)
                        with gr.Row():
                            comic_page_dd = gr.Dropdown([], label="Page", scale=3)
                            comic_layout_dd = gr.Dropdown(
                                cz_comic_layouts, value="4-grid", label="Layout",
                                scale=2)
                            comic_role_dd = gr.Dropdown(
                                list(cz_comic_roles), value="story",
                                label="Role in the book", scale=2)
                        with gr.Row():
                            comic_addpage_btn = gr.Button("➕ Add page", size="sm")
                            comic_setlayout_btn = gr.Button("🔲 Change layout",
                                                            size="sm")
                            comic_setrole_btn = gr.Button("🏷 Set role", size="sm")
                        gr.Markdown(
                            "*Roles order the BOOK: `cover` pages open it, `back` "
                            "pages close it (even if story pages are added later), "
                            "`title` = a chapter title page. Only `story` pages get "
                            "the folio (enable `page_numbers` in the project's page "
                            "settings). Shrinking a layout reports the removed "
                            "panels and their text — nothing is dropped silently. "
                            "`splash` = one full-page panel.*")
                    with gr.Accordion("🎭 Casting (@Name)", open=False):
                        with gr.Row():
                            comic_cast_dd = gr.Dropdown([], label="Entry", scale=2)
                            comic_cast_name = gr.Textbox(label="Name (@Name)",
                                                         scale=2)
                            comic_cast_kind = gr.Radio(
                                ["character", "setting"], value="character",
                                label="Kind", scale=2)
                        comic_cast_desc = gr.Textbox(
                            lines=2, label="Description (substituted in prompts)")
                        with gr.Row():
                            comic_cast_neg = gr.Textbox(label="Negative", scale=2)
                            comic_cast_loras = gr.Textbox(
                                label="LoRAs (file.safetensors:0.8, ...)", scale=2)
                        comic_cast_refs = gr.Textbox(
                            label="Reference images (relative paths, comma-separated)")
                        with gr.Row():
                            comic_cast_save_btn = gr.Button("💾 Save entry",
                                                            size="sm",
                                                            variant="primary")
                            comic_cast_sheet_btn = gr.Button(
                                "🪪 Generate reference sheet", size="sm")
                            comic_cast_del_btn = gr.Button("🗑 Delete", size="sm")
                        gr.Markdown(
                            "*A `setting` (place, object) substitutes like a "
                            "character but is never picked as the subject of a "
                            "face-detail pass. The reference sheet is what lets "
                            "the lettering RECOGNIZE who is speaking.*")
                    with gr.Accordion("🎨 Style & page format", open=False):
                        comic_style_suffix = gr.Textbox(
                            lines=2, label="Style suffix (appended to every panel prompt)")
                        with gr.Row():
                            comic_style_neg = gr.Textbox(label="Negative (all panels)",
                                                         scale=3)
                            comic_style_bubble = gr.Dropdown(
                                list(cz_comic_bubbles), value="round",
                                label="Default bubble", scale=1)
                        with gr.Row():
                            comic_pg_w = gr.Number(value=2480, label="Page width",
                                                   precision=0)
                            comic_pg_h = gr.Number(value=3508, label="Page height",
                                                   precision=0)
                            comic_pg_margin = gr.Number(value=96, label="Margin",
                                                        precision=0)
                            comic_pg_gutter = gr.Number(value=48, label="Gutter",
                                                        precision=0)
                        with gr.Row():
                            comic_pg_bg = gr.Textbox(value="#ffffff",
                                                     label="Background", scale=2)
                            comic_pg_border = gr.Number(value=0, label="Panel border",
                                                        precision=0, scale=1)
                            comic_style_save_btn = gr.Button("💾 Save style & page",
                                                             size="sm",
                                                             variant="primary")
                    comic_load_btn.click(_comic_load, [comic_dir_tb],
                                         [comic_status, comic_panel_dd, comic_gallery])                         .then(_comic_refresh_editors, [comic_dir_tb],
                              [comic_page_dd, comic_cast_dd, comic_chapter_dd,
                               comic_style_suffix,
                               comic_style_neg, comic_style_bubble, comic_pg_w,
                               comic_pg_h, comic_pg_margin, comic_pg_gutter,
                               comic_pg_bg, comic_pg_border])
                    comic_new_btn.click(_comic_new, [comic_dir_tb],
                                        [comic_status, comic_panel_dd, comic_gallery])                         .then(_comic_refresh_editors, [comic_dir_tb],
                              [comic_page_dd, comic_cast_dd, comic_chapter_dd,
                               comic_style_suffix,
                               comic_style_neg, comic_style_bubble, comic_pg_w,
                               comic_pg_h, comic_pg_margin, comic_pg_gutter,
                               comic_pg_bg, comic_pg_border])
                    comic_panel_dd.change(_comic_pick, [comic_dir_tb, comic_panel_dd],
                                          [comic_text_tb, comic_dlg_tb])
                    comic_save_btn.click(_comic_save_panel,
                                         [comic_dir_tb, comic_panel_dd,
                                          comic_text_tb, comic_dlg_tb],
                                         [comic_status])
                    comic_gen_btn.click(
                        lambda d, p: _comic_generate(d, p, False),
                        [comic_dir_tb, comic_panel_dd],
                        [comic_status, comic_gallery])
                    comic_missing_btn.click(
                        lambda d: _comic_generate(d, None, True),
                        [comic_dir_tb], [comic_status, comic_gallery])
                    comic_compose_btn.click(
                        lambda d: _comic_compose(d),
                        [comic_dir_tb], [comic_status, comic_gallery])
                    comic_pdf_btn.click(lambda d: _comic_export(d, "pdf"),
                                        [comic_dir_tb],
                                        [comic_status, comic_gallery])
                    comic_cbz_btn.click(lambda d: _comic_export(d, "cbz"),
                                        [comic_dir_tb],
                                        [comic_status, comic_gallery])
                    # --- editeurs de structure (pages, casting, style) ---
                    comic_addpage_btn.click(
                        _comic_add_page,
                        [comic_dir_tb, comic_layout_dd, comic_chapter_dd, comic_role_dd],
                        [comic_status, comic_panel_dd, comic_gallery, comic_page_dd])
                    comic_addch_btn.click(
                        _comic_add_chapter,
                        [comic_dir_tb, comic_chname_tb, comic_chsyn_tb],
                        [comic_status, comic_chapter_dd])
                    comic_setrole_btn.click(
                        _comic_set_role, [comic_dir_tb, comic_page_dd, comic_role_dd],
                        [comic_status, comic_page_dd])
                    comic_setlayout_btn.click(
                        _comic_set_layout, [comic_dir_tb, comic_page_dd, comic_layout_dd],
                        [comic_status, comic_panel_dd, comic_gallery, comic_page_dd])
                    comic_cast_dd.change(
                        _comic_cast_pick, [comic_dir_tb, comic_cast_dd],
                        [comic_cast_desc, comic_cast_kind, comic_cast_neg,
                         comic_cast_loras, comic_cast_refs]) \
                        .then(lambda n: gr.update(value=n), [comic_cast_dd],
                              [comic_cast_name])
                    comic_cast_save_btn.click(
                        _comic_cast_save,
                        [comic_dir_tb, comic_cast_name, comic_cast_desc,
                         comic_cast_kind, comic_cast_neg, comic_cast_loras,
                         comic_cast_refs],
                        [comic_status, comic_cast_dd])
                    comic_cast_del_btn.click(
                        _comic_cast_delete, [comic_dir_tb, comic_cast_dd],
                        [comic_status, comic_cast_dd])
                    comic_cast_sheet_btn.click(
                        _comic_sheet, [comic_dir_tb, comic_cast_dd],
                        [comic_status, comic_gallery]) \
                        .then(_comic_cast_pick, [comic_dir_tb, comic_cast_dd],
                              [comic_cast_desc, comic_cast_kind, comic_cast_neg,
                               comic_cast_loras, comic_cast_refs])
                    comic_style_save_btn.click(
                        _comic_style_save,
                        [comic_dir_tb, comic_style_suffix, comic_style_neg,
                         comic_style_bubble, comic_pg_w, comic_pg_h,
                         comic_pg_margin, comic_pg_gutter, comic_pg_bg,
                         comic_pg_border],
                        [comic_status])
                    # A full-screen SPA (a book view, clickable panels, draggable
                    # bubbles) — opened in a tab, like the Asset Browser.
                    comic_studio_btn.click(
                        _comic_studio_open, [comic_dir_tb],
                        [comic_status, gallery_url]) \
                        .then(None, [gallery_url], None,
                              js="(u) => { if (u) window.open(u, '_blank'); }")

            # ===== The Advanced column (on the right, hidden by default like Fooocus) =====
            with gr.Column(scale=2, visible=False) as advanced_col:
                with gr.Tabs():
                    with gr.Tab("Settings"):
                        with gr.Accordion("⭐ Presets", open=False):
                            gr.Markdown("*A preset bundles prompt, styles, size, steps/CFG, "
                                        "sampler, checkpoint, transformer + LoRAs. Load applies "
                                        "them (incl. the model). Create/Update save the current state.*")
                            # Auto-creates a basic preset per local model before
                            # populating the menu (the FP8/INT8-INT4 models are already
                            # excluded by the list).
                            _ensure_model_presets(list_checkpoints())
                            with gr.Row():
                                preset_dd = gr.Dropdown(list_presets(), label="Preset", scale=3)
                                preset_refresh_btn = gr.Button("↻", size="sm", scale=0, min_width=44)
                                preset_load_btn = gr.Button("Load", size="sm", variant="primary", scale=1)
                            with gr.Row():
                                preset_name_tb = gr.Textbox(show_label=False, scale=2, container=False,
                                                            placeholder="new preset name")
                                preset_save_btn = gr.Button("Save as new", size="sm", scale=1)
                                preset_update_btn = gr.Button("Update selected", size="sm", scale=1)
                                preset_delete_btn = gr.Button("Delete", size="sm", variant="stop",
                                                              scale=0, min_width=80)
                            preset_status = gr.Markdown("")
                        performance = gr.Radio(list(PERFORMANCE),
                                               value=CONFIG.get("default_performance", "Turbo (8 steps)"),
                                               label="Performance",
                                               info="Sets steps + guidance. Turbo = your Turbo model; "
                                                    "Base CFG = for a Z-Image Base checkpoint.")
                        aspect = gr.Dropdown(list(ASPECT_RATIOS),
                                             value=CONFIG.get("default_aspect_ratio", "1024 x 1024  (1:1)"),
                                             label="Aspect ratio")
                        force_ratio_cb = gr.Radio(
                            ["Off", "Crop to fit", "Extend (outpaint)"],
                            value=("Extend (outpaint)" if (cz_pipeline.FORCE_RATIO and
                                   cz_pipeline.FORCE_RATIO_MODE == "extend")
                                   else "Crop to fit" if cz_pipeline.FORCE_RATIO else "Off"),
                            label="Force aspect ratio on Upscale/img2img",
                            info="Crop = the loaded image is centre-cropped to the Aspect ratio "
                                 "above before Upscale/img2img (Fooocus-style, edges are lost). "
                                 "Extend = the image is EXTENDED to that ratio instead: the "
                                 "missing bands are outpainted by Z-Image (nothing is lost). "
                                 "Off = keep the input's native ratio.")
                        with gr.Row():
                            width = gr.Slider(*_UI_BOUNDS["width"],
                                              value=int(CONFIG.get("default_width", 1024)),
                                              step=16, label="Width")
                            height = gr.Slider(*_UI_BOUNDS["height"],
                                               value=int(CONFIG.get("default_height", 1024)),
                                               step=16, label="Height")
                        gen_steps = gr.Slider(*_UI_BOUNDS["gen_steps"],
                                              value=int(CONFIG.get("default_gen_steps", 8)),
                                              step=1, label="Generation steps (txt2img)")
                        with gr.Row():
                            guidance = gr.Slider(*_UI_BOUNDS["guidance"],
                                                 value=float(CONFIG.get("default_guidance", 0.0)),
                                                 step=0.5, label="CFG guidance", scale=2,
                                                 info="0 = Z-Image Turbo. Z-Image Base: ~3.5-5. "
                                                      "Higher = for a recipe that asks for it.")
                            sampler_dd = gr.Dropdown(
                                list(SAMPLER_CHOICES),
                                value=(CONFIG.get("default_sampler") or "euler").strip().lower()
                                if (CONFIG.get("default_sampler") or "euler").strip().lower() in SAMPLER_CHOICES
                                else "euler",
                                label="Sampler", scale=1,
                                info="euler = native flow. unipc = UniPC. (DPM++/DPM2a impossible: "
                                     "Z-Image forces custom sigmas.)")
                            schedule_dd = gr.Dropdown(
                                list(SCHEDULE_CHOICES),
                                value=_norm_schedule(CONFIG.get("default_schedule")),
                                label="Schedule", scale=1,
                                info="sigma schedule (ComfyUI-style). sgm_uniform = native Z-Image "
                                     "(what ComfyUI calls 'simple'). beta/karras/exponential remap "
                                     "the sigmas.")
                        # set_sampler/set_schedule return a status: it is DISPLAYED
                        # instead of thrown away (otherwise Gradio warns "returned too many
                        # output values").
                        sampler_status = gr.Markdown(
                            f"Sampler: {cz_pipeline.SAMPLER} / {cz_pipeline.SCHEDULE}")
                        image_number = gr.Slider(*_UI_BOUNDS["image_number"],
                                                 value=int(CONFIG.get("default_image_number", 1)),
                                                 step=1, label="Image number (batch)")
                        seed = gr.Number(value=int(CONFIG.get("default_seed", -1)),
                                         label="Seed (-1 = random)", precision=0)
                        with gr.Row():
                            reuse_seed_btn = gr.Button("♻️ Reuse last seed", size="sm",
                                                       scale=1, min_width=140)
                            no_seed_inc_cb = gr.Checkbox(
                                value=False, scale=1, label="Fix seed (no +1 per image)",
                                info="Batch reuses the same seed for every image (no increment).")

                    with gr.Tab("Styles"):
                        style_search = gr.Textbox(show_label=False, container=False,
                                                  placeholder="Search styles... (e.g. anime, cinematic, sai)")
                        style_category = gr.Dropdown(
                            _style_category_choices(), value="", show_label=False,
                            container=False, elem_id="cz_style_category")
                        style_random = gr.Checkbox(
                            value=False, label="Random style each image",
                            info="Each render picks a random style from the selected ones "
                                 "(or from ALL styles if none selected).")
                        gr.Markdown("*Ticked styles move to the top. Hover a style to see "
                                    "its full name and preview.*")
                        _default_styles = [s for s in (CONFIG.get("default_styles") or [])
                                           if s in STYLES]
                        styles = gr.CheckboxGroup(
                            cz_prompt.style_choices(selected=_default_styles),
                            value=_default_styles,
                            label="Styles (combinable)", elem_id="cz_styles")

                    with gr.Tab("Prompt AI"):
                        gr.Markdown("### Caption model (Auto-describe)")
                        caption_model_dd = gr.Dropdown(
                            _caption_choices([]),
                            value=_current_caption_kind(), label="Caption model",
                            info="Used by Auto-describe (Inpaint/Outpaint) and the Describe "
                                 "fallback. blip-large = richer captions, local. ollama:<model> = "
                                 "one of your Ollama vision models (listed once Ollama is "
                                 "detected): pick a small one, it runs right before the image "
                                 "model; BLIP takes over if Ollama fails. Loads on next use.")
                        caption_model_status = gr.Markdown("")
                        gr.Markdown("### Ollama (optional)")
                        ollama_url = gr.Textbox(value=OLLAMA_URL, label="Ollama URL",
                                                info="Local LLM server. Used for Describe (vision) "
                                                     "and Improve prompt.")
                        detect_btn = gr.Button("Detect Ollama (vision models)", size="sm", variant="primary")
                        ollama_model = gr.Dropdown([], label="Vision model (Describe)",
                                                   interactive=True)
                        improve_model = gr.Dropdown(
                            [], label="Improve model (any text model)", interactive=True,
                            info="Empty = ollama_improve.model in config.txt, else the first "
                                 "installed model.")
                        ollama_status = gr.Markdown("*Detecting Ollama... (Detect scans again). If "
                                                    "Ollama is off, Describe falls back to the "
                                                    "caption model.*")
                        with gr.Row():
                            describe_style_dd = gr.Dropdown(
                                describe_style_choices(), value=cz_ollama.DESCRIBE_STYLE,
                                label="Describe style",
                                info="What Describe and Vision Mix ask the vision model for. "
                                     "Prompt (prose) is the one measured for rebuilding an image.")
                            describe_length_dd = gr.Dropdown(
                                list(DESCRIBE_LENGTHS), value=cz_ollama.DESCRIBE_LENGTH,
                                label="Length",
                                info="Short 60, Medium 120, Long 180, Very long 300 words "
                                     "(Short caption: one sentence).")
                        with gr.Accordion("Instruction sent to the vision model", open=False):
                            describe_preview = gr.Textbox(
                                value=describe_instruction(cz_ollama.DESCRIBE_STYLE,
                                                           cz_ollama.DESCRIBE_LENGTH),
                                lines=6, max_lines=14, interactive=False, show_label=False)
                        gr.Markdown("---")
                        log_level_dd = gr.Dropdown(["quiet", "info", "debug"],
                                                   value={0: "quiet", 1: "info", 2: "debug"}.get(cz_core.LOG_LEVEL, "info"),
                                                   label="Console log level (dev)",
                                                   info="debug = full params, pipe state, VRAM in the .bat console.")
                        log_level_status = gr.Markdown("")

                    with gr.Tab("Models"):
                        offload = gr.Dropdown(choices=list(cz_pipeline.OFFLOAD_CHOICES),
                                              value=cz_pipeline.OFFLOAD_MODE,
                                              label="CPU offload (VRAM)",
                                              info="auto = free-VRAM test at model load picks the fastest SAFE "
                                                   "mode. Details below.")
                        with gr.Row():
                            offload_retest_btn = gr.Button("Re-test VRAM (auto)", size="sm", scale=0)
                            offload_status_md = gr.Markdown(cz_pipeline.offload_status())
                        offload_retest_btn.click(lambda: cz_pipeline.retest_offload(),
                                                 outputs=[offload_status_md])
                        with gr.Accordion("ℹ️  What is CPU offload?", open=False):
                            gr.Markdown(
                                "**CPU offload** moves part of the model weights from VRAM (GPU) to RAM (CPU) "
                                "between steps so large models fit on low-VRAM cards. It is **not** quantization "
                                "— weights stay BF16, they just shuttle between RAM and GPU.\n\n"
                                "- **auto** (default) — at model load, measures the *free* VRAM (all processes "
                                "counted) and picks `none` only when the model + activations provably fit; "
                                "otherwise `model`/`sequential`. The verdict is cached per GPU + model "
                                "(cache/hw_profile.json) — use **Re-test VRAM** after closing/opening another "
                                "GPU app.\n"
                                "- **none** — everything stays in VRAM. **Fastest.** Use it when you have enough "
                                "VRAM (e.g. RTX 5090 / 24GB+).\n"
                                "- **model** — offload per submodule. ~half the VRAM, small slowdown. Good balance "
                                "on 12–16GB cards.\n"
                                "- **sequential** — aggressive, module-by-module. Runs in ~9GB but much slower "
                                "(5–10×). For small cards (8–12GB).\n\n"
                                "⚠️ On Windows, an over-committed model does **not** crash: the NVIDIA driver's "
                                "*Sysmem Fallback* silently spills it to shared RAM and renders become 50–100× "
                                "slower with no error. `auto` exists to avoid exactly that; for a hard OOM error "
                                "instead of a freeze, set *Prefer No Sysmem Fallback* in the NVIDIA Control Panel.")

                        with gr.Accordion("\U0001F4E6 Checkpoints (switch model)", open=True):
                            ckpt_dir_tb = gr.Textbox(value=cz_pipeline.CHECKPOINTS_DIR, label="Checkpoints folder")
                            ckpt_extra_dir_tb = gr.Textbox(
                                value=cz_pipeline.CHECKPOINTS_EXTRA_DIR,
                                label="Extra checkpoints folder (optional)",
                                placeholder="e.g. D:\\models\\Z-Image",
                                info="Merged into the single 'Z-Image checkpoint' list above. Leave empty to disable.")
                            esrgan_dir_tb = gr.Textbox(value=cz_esrgan.ESRGAN_DIR,
                                                       label="ESRGAN_DIR (.pth/.safetensors folder)")
                            with gr.Row():
                                refresh_btn = gr.Button("Refresh ESRGAN", size="sm")
                                save_paths_btn = gr.Button("Save paths", size="sm")
                            paths_status = gr.Markdown("")
                            with gr.Column():
                                _ckpt_names = ZIMAGE_BASE_REPOS + list_checkpoints()
                                _ckpt_value = (cz_pipeline.BASE_REPO if cz_pipeline.BASE_REPO
                                               in _ckpt_names else ZIMAGE_BASE_REPOS[0])
                                ckpt_dd = gr.Dropdown(choices=_ckpt_choices(_ckpt_names),
                                                      value=_ckpt_value, label="Z-Image checkpoint", scale=3,
                                                      info="[format · size] — GGUF stays quantized in VRAM; "
                                                           "FP8/INT8 are dequantized once, then cached")
                                with gr.Row():      # the buttons UNDER the dropdown (full width above)
                                    ckpt_open_btn = gr.Button("\U0001F5BC️ Browse", size="sm", scale=1,
                                                              elem_id="cz_ckpt_open")
                                    ckpt_refresh_btn = gr.Button("Refresh", size="sm", scale=1)
                            civitai_reco_btn = gr.Button(
                                "📊 Apply CivitAI recommended settings", size="sm",
                                variant="secondary")
                            ckpt_status = gr.Markdown("")
                            with gr.Column():
                                transformer_tb = gr.Textbox(
                                    value="", scale=3,
                                    label="Transformer override (HF repo / diffusers folder)",
                                    placeholder="e.g. RunDiffusion/Juggernaut-Z-Image",
                                    info="For community models with an incomplete tokenizer (Juggernaut-Z): "
                                         "loads only the transformer, keeps base VAE/encoder. Set base = Turbo.")
                                with gr.Row():
                                    transformer_apply_btn = gr.Button("Apply override", size="sm",
                                                                      variant="secondary")
                            with gr.Column():
                                te_dd = gr.Dropdown(
                                    choices=_te_choices(), value=cz_pipeline.TEXT_ENCODER or "",
                                    allow_custom_value=True, label="Text encoder",
                                    info="Default: the base repo's own Qwen3-4B. Or a transformers "
                                         "folder (config.json + weights) or HF repo of the SAME "
                                         "size (qwen3, hidden 2560, 36 layers), e.g. an abliterated "
                                         "Qwen3-4B. Pick or paste a path; changing it reloads the "
                                         "model. Omni keeps its own encoder.")
                                with gr.Row():
                                    te_refresh_btn = gr.Button("Refresh encoders", size="sm", scale=1)
                                te_status = gr.Markdown(_te_hint())

                        with gr.Accordion("\U0001F9E9 LoRA (combinable)", open=False):
                            lora_dir_tb = gr.Textbox(value=cz_pipeline.LORAS_DIR, label="LoRA folder")
                            lora_extra_dirs_tb = gr.Textbox(
                                value=";".join(cz_pipeline.LORAS_EXTRA_DIRS),
                                label="Extra LoRA folders (optional, ';' separated)",
                                placeholder="e.g. F:\\sdlibs\\models\\Lora\\_shared",
                                info="Merged into the LoRA lists (slots, Asset Browser, "
                                     "CivitAI enrichment). Same file name: the main folder "
                                     "wins. Config `loras_extra_dirs`.")
                            gr.Markdown(
                                "*Number of slots is set in Advanced > Generation "
                                "(LoRA slots), or config `lora_slots`. Weight range is "
                                f"`{cz_pipeline.LORA_WEIGHT_MIN:g}..{cz_pipeline.LORA_WEIGHT_MAX:g}` "
                                "(config `lora_weight_min` / `lora_weight_max`) — a "
                                "**negative** weight inverts the LoRA's effect.*")
                            _lchoices = ["None"] + list_loras()
                            lora_dds, lora_lws, lora_rows, lora_open_btns = [], [], [], []
                            for _i in range(MAX_LORA_SLOTS):
                                with gr.Row(visible=(_i < LORA_SLOTS)) as _row:
                                    _dd = gr.Dropdown(choices=_lchoices, value="None",
                                                      label=f"LoRA {_i + 1}", scale=3)
                                    _ob = gr.Button("\U0001F5BC️", size="sm", scale=0, min_width=44)
                                    _lw = gr.Slider(cz_pipeline.LORA_WEIGHT_MIN,
                                                    cz_pipeline.LORA_WEIGHT_MAX,
                                                    value=float(cz_pipeline.LORA_WEIGHT),
                                                    step=0.05, label=f"Weight {_i + 1}", scale=2,
                                                    elem_classes="cz-lora-weight")
                                lora_dds.append(_dd)
                                lora_lws.append(_lw)
                                lora_rows.append(_row)
                                lora_open_btns.append(_ob)
                            lora_refresh_btn = gr.Button("Refresh LoRA list", size="sm")
                            lora_keywords_tb = gr.Textbox(label="Keywords / trigger words", lines=2,
                                                          placeholder="Auto-filled from the selected LoRA(s).")
                            with gr.Row():
                                lora_kw_btn = gr.Button("Get keywords", size="sm")
                                lora_kw_to_prompt_btn = gr.Button("Add to prompt", size="sm", variant="primary")
                            lora_status = gr.Markdown("")
                            with gr.Accordion("\U0001F50E Search CivitAI (download a missing LoRA)",
                                              open=False):
                                gr.Markdown(
                                    "*Search a LoRA by name on CivitAI. A `<lora:name>` tag "
                                    "missing from the prompt pre-fills the search (leave the "
                                    "field empty). Download goes to the LoRA folder, with "
                                    "SHA256 check + preview/trigger words fetched.*")
                                with gr.Row():
                                    civ_lora_q = gr.Textbox(
                                        show_label=False, scale=3, container=False,
                                        placeholder="LoRA name (empty = last missing <lora:...> tag)")
                                    civ_lora_zonly = gr.Checkbox(value=True, label=_CIV_FILTER_LABEL,
                                                                 scale=1)
                                    civ_lora_search_btn = gr.Button("Search", size="sm",
                                                                    variant="primary", scale=1,
                                                                    min_width=90)
                                civ_lora_dd = gr.Dropdown(choices=[], value=None,
                                                          label="Candidates (base model in brackets)")
                                civ_lora_state = gr.State({})
                                civ_lora_dl_btn = gr.Button("⬇ Download to LoRA folder",
                                                            size="sm")
                                civ_lora_status = gr.Markdown("")

                        with gr.Accordion("\U0001F3B2 Wildcards", open=False):
                            gr.Markdown("*`__name__` in the prompt -> a random line from name.txt "
                                        "(nested, reproducible per seed). Pick a file to view/edit it, "
                                        "Insert to add it to the prompt, or Create a new one.*")
                            wild_dir_tb = gr.Textbox(value=cz_prompt.WILDCARDS_DIR, label="Wildcards folder")
                            with gr.Row():
                                wild_dd = gr.Dropdown(["None"] + list_wildcards(), value="None",
                                                      label="Wildcard file", scale=3)
                                wild_refresh_btn = gr.Button("Refresh", size="sm", scale=1, min_width=90)
                                wild_insert_btn = gr.Button("Insert __name__", size="sm", scale=1,
                                                            variant="primary", min_width=140)
                            wild_editor = gr.Textbox(label="Contents (one option per line)", lines=8,
                                                     placeholder="Select a file above to view/edit, "
                                                                 "or type lines for a new one.")
                            with gr.Row():
                                wild_save_btn = gr.Button("Save", size="sm")
                                wild_new_name = gr.Textbox(show_label=False, scale=2, container=False,
                                                           placeholder="new_wildcard_name (no extension)")
                                wild_create_btn = gr.Button("Create new", size="sm", variant="primary")
                            wild_status = gr.Markdown("")

                        with gr.Accordion("\U0001F5BC️ Omni / Edit (multi-reference)", open=False):
                            gr.Markdown("*The Reference (Omni) tab stays hidden until a model is set "
                                        "here (then restart). Z-Image-Omni-Base / Z-Image-Edit are not "
                                        "released yet. For a reference image now, use img2img.*")
                            omni_model_tb = gr.Textbox(value=CONFIG.get("zimage_omni_model", ""),
                                                       label="Omni model (HF repo or local folder)",
                                                       info="Needs SigLIP. Set it then restart to enable "
                                                            "the Reference (Omni) tab.")
                            omni_check_btn = gr.Button("Check Omni availability (Hugging Face)", size="sm")
                            omni_status = gr.Markdown("")

                    with gr.Tab("Save"):
                        save_mode = gr.Radio(choices=["display", "local", "alongside", "custom"],
                                             value=DEFAULT_SAVE_MODE, label="Save mode")
                        output_dir = gr.Textbox(value=DEFAULT_OUTPUT_DIR, label="Output folder")
                        output_format = gr.Dropdown(choices=list(SUPPORTED_FORMATS),
                                                    value=DEFAULT_OUTPUT_FORMAT, label="Output format")

                        gr.Markdown("### \U0001F5BC️ Asset Browser")
                        gr.Markdown("*Standalone gallery page (thumbnails + metadata + lightbox) "
                                    "built into the output folder, opened in a new tab. Reindex to "
                                    "(re)build it from your saved images.*")
                        with gr.Row():
                            ab_thumb_size = gr.Slider(96, 512, value=int(_ab_get("thumbnail_size")),
                                                      step=32, label="Thumbnail size")
                            ab_quality = gr.Slider(40, 100, value=int(_ab_get("thumbnail_quality")),
                                                   step=5, label="Thumbnail quality")
                        with gr.Row():
                            ab_blur = gr.Checkbox(value=bool(_ab_get("blur_thumbnails")),
                                                  label="Blur thumbnails (NSFW)")
                            ab_gen_thumbs = gr.Checkbox(value=bool(_ab_get("generate_thumbnails")),
                                                        label="Generate thumbnails")
                        with gr.Row():
                            ab_cache_tb = gr.Textbox(
                                value=str(_ab_get("cache_dir") or ""), scale=3,
                                label="Thumbnail cache folder",
                                placeholder=os.path.join(HERE, "cache") + "  (default: app folder, gitignored)",
                                info="Empty = <app>/cache (fast disk). 'output' = next to the images "
                                     "(<out>/_index/thumbs). Any path = custom cache (e.g. an SSD).")
                            ab_cache_save_btn = gr.Button("Save cache folder", size="sm", scale=1)
                        with gr.Row():
                            ab_open_btn = gr.Button("\U0001F5BC️ Open Asset Browser",
                                                    variant="primary", size="sm")
                            ab_reindex_btn = gr.Button("Rebuild ALL thumbnails (force)", size="sm")
                        ab_open_link = gr.HTML("")
                        ab_status = gr.Markdown("")

                    with gr.Tab("Advanced"):
                        gr.Markdown("### Hugging Face access (gated models)")
                        hf_token_tb = gr.Textbox(
                            value="", type="password", label="HF token",
                            placeholder="hf_... (for gated models, e.g. FLUX.1-Krea-dev)",
                            info="Saved to preferences.json (gitignored) and applied immediately. "
                                 "Leave empty to keep the current token.")
                        hf_token_save_btn = gr.Button("Save token", size="sm", variant="primary")
                        hf_token_status = gr.Markdown(
                            "✅ A Hugging Face token is currently set."
                            if hf_token_is_set() else
                            "No HF token set (only needed for gated models).")

                        gr.Markdown("### CivitAI access (previews / trigger words)")
                        civitai_key_tb = gr.Textbox(
                            value="", type="password", label="CivitAI API key",
                            placeholder="CivitAI token (optional)",
                            info="Saved to preferences.json (gitignored). Used by 'Fetch from "
                                 "CivitAI' in the Asset Browser. Public models work without a key; "
                                 "a key unlocks gated/NSFW previews and avoids rate limits.")
                        civitai_key_save_btn = gr.Button("Save key", size="sm", variant="primary")
                        civitai_key_status = gr.Markdown(
                            "✅ A CivitAI key is set." if cz_civitai.API_KEY
                            else "No CivitAI key set (public models still work).")

                        gr.Markdown("### Metadata")
                        meta_scheme_dd = gr.Dropdown(
                            choices=[("crispz (json)", "crispz"),
                                     ("a1111 (plain text — Civitai-compatible)", "a1111")],
                            value=(CONFIG.get("metadata_scheme") or "crispz").lower(),
                            label="Metadata scheme (PNG output)",
                            info="a1111 adds a 'parameters' chunk to PNGs so Civitai reads the "
                                 "prompt/seed/params. crispz metadata (chunk + sidecar) is kept in both.")
                        meta_scheme_status = gr.Markdown("")

                        gr.Markdown("### Generation")
                        wildcards_order_cb = gr.Checkbox(
                            value=bool(CONFIG.get("wildcards_in_order", False)),
                            label="Read wildcards in order",
                            info="Batch: each image takes the NEXT line of the wildcard file "
                                 "(deterministic) instead of a random one.")
                        wild_order_status = gr.Markdown("")
                        live_preview_cb = gr.Checkbox(
                            value=cz_pipeline.LIVE_PREVIEW_ENABLED,
                            label="Live preview while rendering",
                            info="Show the image as it forms, in the Result gallery, during "
                                 "the denoise. The latents are projected to RGB through a "
                                 "16x3 matrix -- about 1.5 ms a step, where a real VAE decode "
                                 "would nearly double an 8-step Turbo render. It is an "
                                 "approximation: composition and broad colours are right, fine "
                                 "detail is not. Off removes the whole thing (no callback on "
                                 "the denoise, no frames). Applied live; config "
                                 "`live_preview.enabled` sets the startup value.")
                        save_pre_upscale_cb = gr.Checkbox(
                            value=bool(CONFIG.get("save_pre_upscale", False)),
                            label="Also save pre-upscale image",
                            info="In txt2img + auto-upscale, also save the original txt2img image "
                                 "(before ESRGAN/refine), tagged 'txt2img'.")
                        lora_slots_num = gr.Slider(1, MAX_LORA_SLOTS, value=LORA_SLOTS, step=1,
                                                   label="LoRA slots (Models > LoRA)",
                                                   info="How many LoRA slots to show. Applied live and "
                                                        "persisted (preferences.json).")
                        detailer_denoise_sl = gr.Slider(
                            0.1, 0.7, value=cz_detailer.DETAILER_DENOISE, step=0.05,
                            label="Face detailer denoise (🔧 Detail faces)",
                            info="Strength of the per-face refine pass. 0.3-0.4 sharpens "
                                 "details; higher starts changing the identity. Applied live.")
                        hand_denoise_sl = gr.Slider(
                            0.1, 0.7, value=cz_detailer.HAND_DENOISE, step=0.05,
                            label="Hand detailer denoise (🖐 Detail hands)",
                            info="Hands usually need a bit more than faces (0.4-0.5) to fix "
                                 "fingers; too high invents a different hand. Applied live.")

        # Toggles facon Fooocus
        advanced_cb.change(lambda v: gr.update(visible=bool(v)), advanced_cb, advanced_col)
        use_input.change(lambda v: gr.update(visible=bool(v)), use_input, input_group)
        # PNG Info: read an image's metadata + send it to the fields
        meta_reader.change(_ui_read_meta, [meta_reader], [input_meta_md, meta_state])
        # TrustMark decoding on demand (CPU, ~4s on the first call then ~0.1s)
        meta_wm_btn.click(lambda p: _ui_read_meta(p, check_wm=True),
                          [meta_reader], [input_meta_md, meta_state])
        meta_to_prompt_btn.click(
            lambda m: (gr.update(value=(m or {}).get("prompt", "")),
                       gr.update(value=(m or {}).get("negative", ""))),
            [meta_state], [prompt, negative])
        meta_apply_all_btn.click(_ui_meta_apply_all, [meta_state],
                                 [input_meta_md, prompt, negative, seed, gen_steps, guidance,
                                  width, height, sampler_dd, schedule_dd]) \
            .then(set_sampler, [sampler_dd], [sampler_status]) \
            .then(set_schedule, [schedule_dd], [sampler_status])

        # Vary (Fooocus style): one click arms a pure img2img (ESRGAN off) at a fixed
        # denoise, opens the Input Image panel, and leaves the user to press Generate.
        def _ui_vary(d):
            return (gr.update(value=True), gr.update(value=False), gr.update(value=True),
                    gr.update(value=float(d)),
                    f"🎲 **Vary {'subtle' if d < 0.4 else 'strong'}** armed — img2img only "
                    f"(ESRGAN off), denoise **{d}**. Drop an image in Input Image, then "
                    f"press **Generate**.")
        _vary_outs = [use_input, do_esrgan_cb, do_refine_cb, denoise, report]
        vary_subtle_btn.click(lambda: _ui_vary(0.25), None, _vary_outs) \
            .then(lambda v: gr.update(visible=bool(v)), use_input, input_group)
        vary_strong_btn.click(lambda: _ui_vary(0.6), None, _vary_outs) \
            .then(lambda v: gr.update(visible=bool(v)), use_input, input_group)
        meta_to_seed_btn.click(
            lambda m: gr.update(value=int((m or {}).get("seed"))) if (m or {}).get("seed") is not None
            else gr.update(),
            [meta_state], [seed])
        aspect.change(_set_aspect, [aspect], [width, height]) \
              .then(_ui_set_force_ratio, [force_ratio_cb, aspect], None)
        force_ratio_cb.change(_ui_set_force_ratio, [force_ratio_cb, aspect], None)
        performance.change(_set_performance, [performance], [gen_steps, guidance])
        # The same rebuild on a search, a category change and a tick (ticked styles first).
        for _ev in (style_search.change, style_category.change, styles.change):
            _ev(_filter_styles, [style_search, style_category, styles], [styles],
                show_progress="hidden")

        # Actions
        hf_token_save_btn.click(_save_hf_token, [hf_token_tb], [hf_token_tb, hf_token_status])
        civitai_key_save_btn.click(_save_civitai_key, [civitai_key_tb],
                                   [civitai_key_tb, civitai_key_status])
        meta_scheme_dd.change(set_metadata_scheme, [meta_scheme_dd], [meta_scheme_status])
        wildcards_order_cb.change(set_wildcards_in_order, [wildcards_order_cb], [wild_order_status])
        save_pre_upscale_cb.change(cz_pipeline.set_save_pre_upscale, [save_pre_upscale_cb], None)
        live_preview_cb.change(cz_pipeline.set_live_preview, [live_preview_cb], None)
        detail_faces_cb.change(cz_detailer.set_enabled, [detail_faces_cb], None)
        detail_hands_cb.change(cz_detailer.set_hands_enabled, [detail_hands_cb], None)
        detailer_denoise_sl.change(_ui_set_detailer_denoise, [detailer_denoise_sl], None)
        hand_denoise_sl.change(_ui_set_hand_denoise, [hand_denoise_sl], None)
        lora_slots_num.change(_ui_set_lora_slots, [lora_slots_num], lora_rows)
        refresh_btn.click(_refresh_models, [esrgan_dir_tb], [esrgan, paths_status])
        save_paths_btn.click(_save_paths_to_prefs,
                             [esrgan_dir_tb, ckpt_dir_tb, ckpt_extra_dir_tb, lora_dir_tb, wild_dir_tb],
                             [paths_status])
        wild_refresh_btn.click(_ui_wild_refresh, [wild_dir_tb], [wild_dd, wild_status])
        wild_dd.change(_ui_wild_load, [wild_dd], [wild_editor, wild_status])
        wild_insert_btn.click(_ui_wild_insert, [wild_dd, prompt], [prompt, wild_status])
        wild_save_btn.click(_ui_wild_save, [wild_dd, wild_editor], [wild_status])
        wild_create_btn.click(_ui_wild_create, [wild_new_name, wild_editor],
                              [wild_dd, wild_status, wild_new_name])
        ckpt_refresh_btn.click(_refresh_checkpoints, [ckpt_dir_tb, ckpt_extra_dir_tb],
                               [ckpt_dd, ckpt_status, preset_dd])
        ckpt_dd.change(_apply_checkpoint, [ckpt_dd], [ckpt_status, gen_steps, guidance, performance]) \
            .then(_ui_refresh_text_encoders, None, [te_dd, te_status])
        # CivitAI community settings -> steps/CFG/sampler/schedule (programmatic
        # updates do not fire .change, hence the explicit .then calls).
        civitai_reco_btn.click(_ui_civitai_reco, [ckpt_dd],
                               [ckpt_status, gen_steps, guidance, sampler_dd, schedule_dd]) \
            .then(set_sampler, [sampler_dd], [sampler_status]) \
            .then(set_schedule, [schedule_dd], [sampler_status])
        transformer_apply_btn.click(_apply_transformer_repo, [transformer_tb],
                                    [ckpt_status, gen_steps, guidance, performance])
        te_dd.change(_ui_set_text_encoder, [te_dd], [te_status])
        te_refresh_btn.click(_ui_refresh_text_encoders, None, [te_dd, te_status])
        lora_refresh_btn.click(_refresh_loras, [lora_dir_tb, lora_extra_dirs_tb],
                               lora_dds + [lora_status])
        # slots entrelaces: dd1, lw1, dd2, lw2, ... (attendu par _apply_loras/_ui_loras_apply)
        _lora_slots = [c for _pair in zip(lora_dds, lora_lws) for c in _pair]
        for _c in lora_dds:
            _c.change(_ui_loras_apply, _lora_slots, [lora_status, lora_keywords_tb])
        for _c in lora_lws:
            _c.change(_apply_loras, _lora_slots, [lora_status])
        lora_kw_btn.click(_ui_loras_keywords, lora_dds,
                          [lora_keywords_tb, lora_status])
        lora_kw_to_prompt_btn.click(_ui_kw_to_prompt, [prompt, lora_keywords_tb], [prompt])
        # A CivitAI search by name (a LoRA missing from a <lora:...> or free input) +
        # a download into LORAS_DIR -> refreshes the choices of every slot.
        civ_lora_search_btn.click(_ui_civitai_lora_search, [civ_lora_q, civ_lora_zonly],
                                  [civ_lora_q, civ_lora_dd, civ_lora_state, civ_lora_status])
        civ_lora_dl_btn.click(_ui_civitai_lora_download, [civ_lora_dd, civ_lora_state],
                              lora_dds + [civ_lora_status])
        # ----- Presets (Settings) -----
        _preset_scalars = [prompt, negative, styles, width, height, gen_steps, guidance,
                           sampler_dd, schedule_dd, image_number, ckpt_dd, transformer_tb]
        _preset_io = _preset_scalars + lora_dds + lora_lws
        preset_refresh_btn.click(lambda: gr.update(choices=list_presets()), None, [preset_dd])
        preset_load_btn.click(_ui_preset_load, [preset_dd], _preset_io) \
            .then(_ui_apply_ckpt_silent, [ckpt_dd], [ckpt_status]) \
            .then(_ui_apply_transformer_silent, [transformer_tb], [ckpt_status]) \
            .then(_apply_loras, _lora_slots, [lora_status]) \
            .then(set_sampler, [sampler_dd], [sampler_status]) \
            .then(set_schedule, [schedule_dd], [sampler_status])
        preset_save_btn.click(_ui_preset_save, [preset_name_tb] + _preset_io, [preset_dd, preset_status])
        preset_update_btn.click(_ui_preset_save, [preset_dd] + _preset_io, [preset_dd, preset_status])
        preset_delete_btn.click(_ui_preset_delete, [preset_dd], [preset_dd, preset_status])
        omni_model_tb.change(lambda r: (set_omni_model(r), f"Omni model set: {r or '(none)'}")[1],
                             [omni_model_tb], [omni_status])
        omni_check_btn.click(_ui_check_omni, None, [omni_status])
        omni_check_btn2.click(_ui_check_omni, None, [omni_status2])
        ab_reindex_btn.click(_ui_ab_reindex,
                             [output_dir, ab_thumb_size, ab_quality, ab_blur, ab_gen_thumbs],
                             [ab_open_link, ab_status])
        # Open Asset Browser in a new tab (fast: manifest now, thumbnails in background).
        ab_cache_save_btn.click(_ui_set_ab_cache, [ab_cache_tb], [ab_status])
        ab_open_btn.click(_ui_gallery_open, [output_dir], [ab_status, gallery_url]).then(
            None, [gallery_url], None, js="(u) => { if (u) window.open(u, '_blank'); }")
        # The 🖼️ icons: open the Asset Browser focused on the selected checkpoint /
        # LoRA.
        _open_js = "(u) => { if (u) window.open(u, '_blank'); }"
        ckpt_open_btn.click(lambda n: _asset_focus_url("models", n), [ckpt_dd],
                            [ckpt_status, gallery_url]).then(None, [gallery_url], None, js=_open_js)
        for _dd, _ob in zip(lora_dds, lora_open_btns):
            _ob.click(lambda n: _asset_focus_url("loras", n), [_dd],
                      [lora_status, gallery_url]).then(None, [gallery_url], None, js=_open_js)
        log_level_dd.change(set_log_level, [log_level_dd], [log_level_status])
        caption_model_dd.change(_ui_set_caption_model, [caption_model_dd], [caption_model_status])
        detect_btn.click(_ui_detect_ollama, [ollama_url], [ollama_model, ollama_status, caption_model_dd])
        detect_btn.click(_ui_detect_improve_models, [ollama_url], [improve_model])
        ollama_model.change(_ui_remember_vision_model, [ollama_model], None)
        describe_style_dd.change(_ui_set_describe_style, [describe_style_dd, describe_length_dd],
                                 [describe_preview])
        describe_length_dd.change(_ui_set_describe_style, [describe_style_dd, describe_length_dd],
                                  [describe_preview])
        describe_btn.click(_ui_describe, [describe_img, ollama_model, ollama_url], [prompt, describe_status])
        improve_btn.click(_ui_improve, [prompt, improve_model, ollama_url], [prompt, improve_status])
        improve_dir_btn.click(_ui_toggle_panel, [improve_dir_open],
                              [improve_dir_open, improve_dir_row])
        improve_dir_go.click(_ui_improve, [prompt, improve_model, ollama_url, improve_directives],
                             [prompt, improve_status])
        improve_neg_btn.click(_ui_improve_negative, [negative, improve_model, ollama_url],
                              [negative, improve_status])
        improve_neg_dir_btn.click(_ui_toggle_panel, [improve_neg_dir_open],
                                  [improve_neg_dir_open, improve_neg_dir_row])
        improve_neg_dir_go.click(_ui_improve_negative,
                                 [negative, improve_model, ollama_url, improve_neg_directives],
                                 [negative, improve_status])
        compose_btn.click(_ui_compose, [cref1, cref2, cref3, cref4, ollama_model, ollama_url],
                          [prompt, compose_status])
        vmix_dir_btn.click(_ui_toggle_panel, [vmix_dir_open], [vmix_dir_open, vmix_dir_row])
        vmix_dir_go.click(_ui_compose,
                          [cref1, cref2, cref3, cref4, ollama_model, ollama_url, vmix_directives],
                          [prompt, compose_status])
        rembg_btn.click(_ui_remove_bg, [rembg_img, history, save_mode, output_dir],
                        [out, report, history, history_gallery])
        faceswap_restore_cb.change(set_faceswap_restore,
                                   [faceswap_restore_cb, faceswap_restore_blend],
                                   [faceswap_restore_status])
        faceswap_restore_blend.change(set_faceswap_restore,
                                      [faceswap_restore_cb, faceswap_restore_blend],
                                      [faceswap_restore_status])
        _fs_quality_inputs = [faceswap_occlusion_cb, faceswap_regions_cb, faceswap_color_cb,
                              faceswap_restore_model, faceswap_fidelity]
        for _c in _fs_quality_inputs:
            _c.change(set_faceswap_quality, _fs_quality_inputs, [faceswap_quality_status])
        # The unified Inpaint / Outpaint / Reframe tab: the mode shows the right
        # controls.
        edit_mode.change(
            lambda mo: (gr.update(visible="expand" in mo.lower()),
                        gr.update(visible="reframe" in mo.lower())),
            [edit_mode], [expand_group, reframe_group])
        center_btn.click(lambda: ["Left", "Right", "Top", "Bottom"], None, [inpaint_outpaint])
        edit_btn.click(_ui_edit,
                       [edit_mode, inpaint_editor, inpaint_outpaint, reframe_ratio, reframe_fit,
                        edit_autodescribe, edit_harmonize, edit_harmonize_denoise,
                        prompt, negative, styles, guidance, offload, gen_steps,
                        edit_strength, seed, save_mode, output_dir, output_format, history],
                       [out, report, history, history_gallery])
        # Fooocus-style Stop: it runs alongside Generate (a separate thread) and sets
        # the stop flag + interrupts the running denoise loop.
        stop_btn.click(request_stop, None, [report])
        clear_hist_btn.click(_ui_clear_history, None, [history, history_gallery])
        load_out_btn.click(_ui_load_outputs, [output_dir], [history, history_gallery])
        # The output folder's gallery -> the Asset Browser in a new tab
        gallery_btn.click(_ui_gallery_open, [output_dir], [gallery_status, gallery_url]).then(
            None, [gallery_url], None, js="(u) => { if (u) window.open(u, '_blank'); }")
        preset.change(_apply_preset, [preset],
                      [factor, denoise, refine_steps, tile, overlap, refine_tile, refine_overlap, offload])
        # Sampler (euler/unipc) + schedule (sgm_uniform/beta/karras/exp): applies the
        # chosen scheduler to the cached pipes (no reload).
        sampler_dd.change(set_sampler, [sampler_dd], [sampler_status])
        schedule_dd.change(set_schedule, [schedule_dd], [sampler_status])
        # Seed (Fooocus-style): reuse the last render's concrete seed + lock the seed.
        reuse_seed_btn.click(lambda: gr.update(value=int(cz_pipeline._LAST_SEED)), None, [seed])
        no_seed_inc_cb.change(cz_pipeline.set_no_seed_increment, [no_seed_inc_cb], None)
        _gen_inputs = [prompt, negative, styles, style_random, use_input, inp, input_mode,
                       ref1, ref2, ref3, ref4,
                       faceswap_enable, faceswap_src,
                       width, height, gen_steps, image_number,
                       seed, guidance, offload, esrgan, do_esrgan_cb, do_refine_cb, refine_first_cb, factor, denoise, refine_steps,
                       tile, overlap, refine_tile, refine_overlap, save_mode, output_dir, output_format,
                       history, auto_upscale_cb]
        _gen_outputs = [out, report, history, history_gallery]
        # show_progress_on=report: by default gradio's spinner COVERS every output
        # component while the event runs. This one yields a frame per denoise step,
        # so the gallery strobed -- image and spinner replacing each other all the way
        # through the render. Pointing the animation at the report just below leaves
        # the forming image alone and keeps the progress text ('Omni compose...',
        # 'Harmonizing...') in view.
        btn.click(_with_live_preview(_ui_generate), inputs=_gen_inputs,
                  outputs=_gen_outputs, show_progress_on=[report])
        if JOB_QUEUE_ENABLED:
            _q_panel = [queue_state, queue_sel, queue_md, queue_add_btn]
            queue_add_btn.click(_ui_queue_add, [*_gen_inputs, queue_state], _q_panel)
            queue_up_btn.click(lambda it, s: _ui_queue_move(it, s, -1),
                               [queue_state, queue_sel], _q_panel)
            queue_down_btn.click(lambda it, s: _ui_queue_move(it, s, +1),
                                 [queue_state, queue_sel], _q_panel)
            queue_rm_btn.click(_ui_queue_remove, [queue_state, queue_sel], _q_panel)
            queue_clear_btn.click(_ui_queue_clear, [queue_state], _q_panel)
            queue_run_btn.click(_ui_queue_run, [queue_state, history],
                                [*_q_panel, out, report, history, history_gallery])
            # A soft pause: finishes the running job then suspends (Stop, for its
            # part, interrupts the render in mid-flight; the interrupted job stays in the
            # queue)
            queue_pause_btn.click(_q_request_pause, None, [report])
        if XYZ_ENABLED:
            xyz_build_btn.click(_ui_xyz_build,
                                [*_gen_inputs, xyz_xa, xyz_xv, xyz_ya, xyz_yv, xyz_za, xyz_zv,
                                 queue_state],
                                [*_q_panel, xyz_status])
            if XYZ_SUGGEST:
                for _dd, _tb, _sg in ((xyz_xa, xyz_xv, xyz_xs), (xyz_ya, xyz_yv, xyz_ys),
                                      (xyz_za, xyz_zv, xyz_zs)):
                    _dd.change(_ui_xyz_axis_changed, [_dd], [_tb])
                    _sg.click(_ui_xyz_fill, [_dd, _tb], [_tb])
        # A click on an image of the result -> a Download button with the real file name.
        out.select(_pick_download, None, [result_dl])
        # Vision Mix & Generate: merges the refs into one prompt, then generates (txt2img).
        vmix_gen_btn.click(
            _ui_compose, [cref1, cref2, cref3, cref4, ollama_model, ollama_url],
            [prompt, compose_status]
        ).then(_ui_generate, inputs=_gen_inputs, outputs=_gen_outputs)
        # On page load: detects Ollama and picks the remembered vision model back up.
        demo.load(_ui_detect_ollama, [ollama_url], [ollama_model, ollama_status, caption_model_dd])
        demo.load(_ui_detect_improve_models, [ollama_url], [improve_model])
        if JOB_QUEUE_ENABLED:
            # ... and re-seeds the queue from disk: the module-level snapshot taken when
            # build_ui ran goes stale on the first mutation (see _ui_queue_reload).
            demo.load(_ui_queue_reload, None, _q_panel)
    global _DEMO
    _DEMO = demo  # to authorise on the fly the output folders changed in the UI
    return demo

