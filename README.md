# crispz-studio

> Z-Image txt2img + upscaler/detailer studio (a Fooocus-style fork of
> [crispz](https://github.com/mikecastrodemaria/crispz)).
> Current version: **1.16.0** — see [CHANGELOG.md](CHANGELOG.md).

![crispz-studio — Z-Image creation + enhancement studio](assets/screenshot.png)

A standalone Z-Image **creation + enhancement** tool, **100% local**, no ComfyUI /
SwarmUI. On top of crispz's upscaler it adds:

- **Text → Image** (`ZImagePipeline`): generate from a prompt, with an optional
  **Upscale after generate** toggle (under the Generate button) that auto-chains each
  image — txt2img or Reference (Omni) — through the ESRGAN + refine pipeline, no manual
  step. CLI equivalent:
  `--txt2img --upscale` (see README_CLI.md).
- **Image → Upscale** (the crispz pipeline): Real-ESRGAN + Z-Image refine, 4K tiling —
  plus one-click **🎲 Vary (subtle / strong)** (pure img2img re-roll of an input image,
  denoise 0.25 / 0.6, Fooocus-style).
- **Force aspect ratio on Upscale/img2img** (Settings > Aspect ratio): a 3-way radio.
  **Off** keeps the input's native ratio; **Crop to fit** centre-crops the input to the
  Aspect-ratio dropdown before processing (Fooocus-style, edges lost); **Extend
  (outpaint)** reaches the ratio by **generating the missing bands** instead — nothing
  is cropped, the centre stays pixel-for-pixel intact, and a light seam-blend img2img
  pass (config `force_ratio_extend_denoise`, default 0.22) fuses the band junctions.
  Config: `force_upscale_ratio`, `force_ratio_mode` (`crop`/`extend`).
- **Job queue**: `+ Queue` snapshots ALL current settings (incl. model, LoRAs, sampler)
  into a labeled job list; `Run queue` chains them unattended (overnight batches with
  different models/settings). **⏸ Pause finishes the current job then halts**;
  **Stop interrupts it mid-render and the interrupted job stays queued** (re-run
  entirely on resume) — either way no job is ever lost, the queue is saved to
  `cache/queue.json` after every change/job and **restored at startup**. VRAM
  is purged automatically only when the model changes between jobs.
- **X/Y/Z grid**: vary 1–3 parameters (checkpoint, sampler, steps, guidance, denoise,
  ESRGAN model, LoRA file, LoRA weight, Performance preset, **full Prompt (A/B test)**,
  Prompt S/R…) — every combo becomes a queued job and the run ends with an **annotated
  contact sheet** per Z value (X columns × Y rows) saved in the output folder and shown
  in the gallery. The values fields **autosuggest after 3 typed characters** (checkpoints
  and LoRAs validated at startup for those axes; `__wildcards__` on the Prompt axes),
  ↑/↓ + Tab/Enter, comma-separated segments respected.
- **Tag autocomplete** in the prompt/negative fields: suggestions as you type from tag
  CSVs (downloaded once into `tags/`; drop any `.csv` there to add a source) merged with
  your local `__wildcards__`. Dropdown under the caret, ↑/↓ + Tab/Enter, Escape;
  popularity-ranked, indexed (~sub-ms per keystroke).
- **Inpaint / Outpaint** (one tab, 3 modes): **Brush** repaints a painted mask ·
  **Expand sides** outpaints Left/Right/Top/Bottom (+ **Center**) ~30% per side ·
  **Reframe** to a new aspect ratio (**Contain** = keep the whole image and fill the
  borders, **Cover** = crop to fill). All bounded to the model's ~1 MP sweet spot (no
  pixel blow-up), with blurred-edge fill + feathered seams for clean blends, an optional
  **Auto-describe** (local captioner, no Ollama, automatic when the prompt is empty) to
  guide coherent fills, and an optional **Harmonize** pass (light img2img refine over the
  whole result) to unify grain/light and remove the "added zone" look. Steps follow the
  model.
- **Remove Background** (rembg) and **Face Swap** with optional **GFPGAN restore**.
- **🔧 Auto face detailer** (ADetailer-style): tick *Detail faces* under Generate — after
  each render (and upscale), faces are detected and each is re-refined at high resolution
  (enlarged crop → Z-Image img2img → feathered paste). Denoise slider in Advanced;
  `face_detailer*` config keys.
- **🖐 Auto hand detailer**: same circuit for detected hands (*Detail hands* checkbox;
  `hand_detailer*` config keys). The YOLOv8 hand detector runs as a **pure ONNX
  session** (onnxruntime, CPU by default — `hand_detailer_device`): the torch model is
  exported once to `cache/` in a subprocess, and `ultralytics` is **never imported in
  the app process**. That isolation is a hard requirement, not an optimization — with
  the torch YOLO model merely resident in memory, the offload transfers corrupt the
  shared diffusion weights and renders degrade to mosaic then NaN (checksum-proven
  2026-08-17, see CHANGELOG). The one-time export needs the optional `ultralytics` +
  `onnx` packages (`requirements-extra.txt`); without them the pass logs a clear
  message and does nothing.
- **Models**: one **Z-Image checkpoint** dropdown merging the official base repos
  (Turbo / Z-Image) with single-file `.safetensors` **and `.gguf`** from a main **and**
  an optional extra folder, a **Transformer override** (diffusers repo/folder, e.g.
  Juggernaut-Z), and **multi-LoRA** (configurable **1–10 slots** + trigger words, or
  **`<lora:name:weight>` right in the prompt** — a missing file blocks the run with a
  clear message and a **CivitAI search/download** panel, see below).
  LoRAs from the external Z-Image trainers (a fused `attention.qkv`, a bare
  `attention.out`, `lora_A`/`lora_B` + `.alpha`) are **repaired in memory before the
  load**: diffusers' own converter either refused them outright (`state_dict should be
  empty at this point but has ...to_out.0.alpha`) or loaded them with **no LoRA at all on
  the attention**. The alphas are folded into the up weights and the attention is mapped
  onto the model's names (`to_out.0`, `to_q/to_k/to_v`), using diffusers' own mapping for
  the base checkpoint. Files it already handles keep the untouched path. A console line
  says what was repaired.
  Picking a model also auto-syncs the Performance preset. Supported formats: BF16/FP16,
  **GGUF quants** (Q3..Q8, stay quantized in VRAM), and ComfyUI **FP8 / FP8-scaled /
  INT8-scaled** builds (dequantized to bf16 at load — bf16 memory footprint, the saving
  is disk/download only). AIO bundles (transformer + text encoder + VAE in one file) are
  filtered to the transformer. Still skipped, with a clear console message: misfiled
  LoRAs, SVDQuant/Nunchaku INT4 (needs the nunchaku runtime), foreign-architecture or
  sd.cpp-layout GGUFs.
- **Presets (Fooocus-style)** (Settings > ⭐ Presets): **save / load / update / delete**
  presets — a preset bundles prompt, styles, size, steps/CFG, sampler, checkpoint,
  transformer + LoRAs, and **Load** switches the model/LoRAs too. Stored in `presets/*.json`.
  A **basic preset is auto-created for every loadable model** (on startup and when you
  Refresh the checkpoint list) if it doesn't already exist yet — named after the model,
  with steps/CFG from its profile. Existing presets are never overwritten; skipped
  models (LoRA/SVDQuant files, foreign GGUFs) get none.
- **Seed**: **♻️ Reuse last seed** (refills the real seed of the previous render) + **Fix
  seed** (no +1 per image). A random `-1` seed is resolved to a concrete value so it is
  actually saved in the metadata.
- **Advanced tab** — **metadata scheme** (`crispz` / **a1111** for **Civitai** upload
  compatibility), **read wildcards in order**, **also save pre-upscale image**, live
  **LoRA-slot count**, and the **Hugging Face token** (gated models).
- **PNG Info**: drop an image into *Input Image* to read its embedded **prompt + params**
  (crispz, **A1111/Civitai**, or ComfyUI) — **✨ Apply all** loads everything in one click
  (prompt, negative, seed, steps, CFG, size, sampler/schedule with A1111-name mapping),
  or send just the prompt / seed.
- **AI provenance (EU AI Act art. 50)**: PNG Info also shows a **Provenance** section —
  **C2PA / Content Credentials** manifests are read automatically (Firefly, ChatGPT,
  Gemini outputs carry them; signature state shown), and **🔍 Check invisible watermark**
  decodes a **TrustMark** watermark on demand (CPU, ~4 s first call then ~0.1 s). Set
  `provenance_watermark: "on"` to embed your own invisible TrustMark id (max 9 ASCII
  chars, `provenance_wm_id`) in every saved image — survives JPEG/WebP re-encoding.
  CLI: `--provenance -i img.png`. Both need `trustmark` / `c2pa-python`
  (`requirements-extra.txt`); absence of marks never means "not AI".
- **🎞 Comic (comic-book projects)** (`cz_comic` + Comic accordion + CLI `--comic`):
  chapters → pages → panels with **page layouts** (splash, 4-grid, 5-hero, 9-grid…),
  an **@Name casting** (a character bundles description + Omni refs + LoRAs +
  negatives; a character LoRA wins over the style LoRA; `kind: setting` for
  places), per-panel generation at the panel's **exact ratio** (~1 MP, 32-aligned),
  **vector lettering** drawn AFTER composition (speech/thought bubbles with tails,
  captions, SFX — the model never renders text, it invents letters), with **three
  bubble styles**: `round` (classic ellipse), `rounded` (compact rounded
  rectangle), `angular` (cut corners — harsh/mechanical voice), per line
  (`Rook (angular): ...`) or per project (`style.bubble`). Lettering is
  **face-aware** (insightface): bubbles never cover a face, tails aim at the
  **speaker's mouth** — speakers are **recognized** by comparing panel faces to
  the casting reference portraits (embeddings, `refs[0]`), with reading-order
  fallback — and off-panel voices (narrator, shout from behind) get a generic
  bubble pointing to the panel edge. Page composition with gutters/borders and
  **PDF / CBZ export**. Pages carry a **role in the book** — `cover` opens the
  album, `back` closes it (even if pages are added later), `title` = chapter title
  page — and `story` pages can get an automatic **folio** (`page_numbers: true`).
  Everything is editable from the UI — **📐 Chapters, pages & layouts**
  (add chapter with synopsis, add page with role, change layout — removed panels
  always reported, 🏷 set role), **🎭 Casting** (with
  **🪪 Generate reference sheet**, the portrait that lets the lettering recognize
  the speaker) and **🎨 Style & page format**. Start from
  `comic-project-sample.json` (a full worked album: cover, 4 pages, back cover),
  copied to `comics/exemple-winding-hour/` — load it and hit *Generate missing*. Resume-safe:
  `project.json` is saved after every panel, so a crash costs nothing. Config
  `comic.enabled`; the engine (`cz_comic.py`) is pure geometry — no torch, no GPU —
  and fully unit-tested.
- **Balloon modifiers** in the dialogue syntax: `Name (think): …`, `Name (angular): …`,
  `Name (hidden): …` keeps the line without lettering it (text already drawn in
  the image), `Name (font=comicbd.ttf): …` picks a font (`CAP`/`SFX` accept them
  too); `available_fonts()` lists the system fonts that load plus a `fonts/`
  folder, and `style['font']` is the book's default balloon font.
- **🎬 Comic Studio** (`cz_comicstudio` + `assets/comicstudio/`): a full-page
  **visual editor** for comic projects, opened in its own tab from the 🎞 Comic
  accordion (same mechanics as the Asset Browser: a vanilla HTML/JS SPA written
  into the project folder and served by the app — no extra server). **Book view**:
  page thumbnails in publication order with role badge and folio; click a page to
  edit it. **Page view**: the composed page with **clickable panels** (the layout
  rects) and a side editor — panel text (@Name casting), dialogue (same one-line
  syntax as the accordion), seed, *Generate panel*, *Missing panels*, *Compose
  page/book*. **Draggable balloons** — the thing Gradio can't do: drag a bubble to
  pin it exactly where you want (`pos`, clamped inside its panel, red outline =
  manually placed, double-click resets to auto), drag the yellow dot to re-aim the
  tail at a mouth or an object (`anchor`); the page recomposes immediately.
  Positions live in `project.json` (fractions of the panel) and **survive dialogue
  edits** (they are re-attached to unchanged lines on save). Stateless like the
  accordion: every action re-reads/re-writes `project.json`, so the Studio, the
  accordion, manual edits and the CLI can all work on the same project at once.
  Gated by the same `comic.enabled`.
- **🔌 Family CLI protocol v1** (`czp.bat` / `cz_protocol.py`): a machine-first
  contract shared by the crispz family — **JSON spec in, one-line JSON out**.
  `czp gen --spec spec.json` **routes to the running app** when there is one
  (hidden `cli_caps`/`cli_gen` endpoints; the app's queue serializes the GPU and
  the model stays warm) and only loads the pipeline itself when no instance
  answers (night batch; `--local`/`--remote URL` force a route). `czp caps`
  prints the tool's capabilities (`loras`, `refs`, `seed`…) plus whether an
  instance is running — callers degrade **explicitly**, never silently: unknown
  spec fields, refs, `count>1` all come back as `warnings`, and on the remote
  route `model` overrides are refused (the running instance keeps its model).
  Ops: `gen`, `upscale` (`input` + `factor`/`denoise`; **`factor` 1 = pure
  img2img variation, no ESRGAN stage**), `edit` (image + instruction, needs
  an omni/edit model — `caps.supports.edit`), `inpaint` (image + mask +
  local prompt: only the white area is redrawn, every engine). A broken `config.txt` (invalid
  JSON, e.g. single backslashes in a Windows path) is now reported loudly at
  startup instead of silently falling back to the sample.
  Exit codes: 0 ok · 1 run error · 2 bad spec · 3 unsupported op/protocol ·
  4 no route. Every op of the v1 vocabulary always answers in JSON — one a family
  tool does not implement comes back as code 3 with the reason, never a usage dump
  on stderr (`caps.ops` lists the ops this build implements). One image per call —
  the caller loops. LoRAs hot-swap per call
  (`spec.loras`, or `<lora:file:weight>` tags right inside the prompt —
  extracted before the text encoder sees them). Config
  `cli_protocol.instance_url`.
- **Ollama (optional)**: **Describe** (image→prompt, in a **style** you pick), **Improve
  prompt**, and **Vision Mix** (blend several reference images into one prompt). Models unload from VRAM after
  use. Without Ollama, **Describe** uses a local BLIP captioner (fully offline); **Improve** (prompt and negative, optional directives) needs Ollama.
- **Fooocus-style UI**: big contained preview + batch gallery (arrows + fullscreen),
  prompt + Generate + **Stop**, dark theme, Settings (aspect/performance/batch **1–30**),
  **277 styles** (search + hover previews), and a **crop editor** on every image input.
- **Asset Browser** (standalone gallery, new tab): opens **instantly** (indexing +
  thumbnails in the background, shimmer placeholder → real thumbnail); the thumbnail
  cache can live on a **fast disk** (`asset_browser.cache_dir`, e.g. `"D:/cache"`) when
  the output folder is on a slow HDD/NAS — cold-grid loads go from ~1 s to ~3 ms per
  thumbnail; images save into
  **`out/YYYY-MM-DD/`** date subfolders; a **subfolder sidebar** with counts + per-folder
  **hide** + a **Hidden** toggle (persisted), **defaults to today**; **metadata keyword
  search**, per-image copy/delete, NSFW blur; and **Outputs / LoRAs / Models** source tabs
  (models show a Civitai preview if one sits next to the `.safetensors`, else a placeholder
  + trigger words). A **🔎 Fetch from CivitAI** button (per model, in its lightbox) looks the
  model up by **SHA256** and pulls its **preview + trigger words + example images** (saved as
  `<name>.preview.png` + `<name>.civitai.json`), plus the **community consensus settings**
  (median steps/CFG, majority sampler — shown on the model card, and appliable in one click
  via **📊 Apply CivitAI recommended settings** in Models > Checkpoints). The fetch shows **live progress** (spinner +
  bar: real `Hashing… %` when the file must be hashed, then Querying / Downloading) with an
  inline ✅/⚠️ result. **Video examples are accepted too**: the video LoRAs (Wan, LTX…)
  illustrate themselves with `.mp4` "images" on Civitai — the preview and the search cards
  take the **first frame** (rendered as a JPEG by the Civitai CDN), and the example viewer
  **plays the video** (a ▶ badge marks them). **Example images are clickable** → a full-screen viewer shows each
  example **large with its generation prompt** (Copy prompt) and **← / →** to browse. A small
  **🖼️ icon** next to each **LoRA** dropdown and the **Z-Image checkpoint** dropdown
  (Advanced) opens the Asset Browser **straight to that model's card** (its preview /
  trigger words / examples). A **🔄 Fetch all missing** button (LoRAs / Models tabs)
  enriches the whole folder in one go (same as the standalone `civitai_index.bat` /
  `.sh` — see below); models with a **newer version on CivitAI** get a **⚠ update** badge.
  The badge only counts versions published for the **same base model**: a LoRA whose page
  gains a Krea2 or Flux release is not an update for your Z-Image copy.
  A **🖼 Rebuild ALL thumbnails (force)** button re-generates every thumbnail of the
  current tab from scratch (parallel, live progress) — for when a thumbnail is corrupt or
  you changed `thumbnail_size`.
  Plus a per-session history in the app. The **Output folder** can point
  anywhere (even another drive); a folder typed into the UI at runtime is auto-authorised,
  so the browser opens without a Gradio *"File not allowed"* error. (In `config.txt`, write
  Windows paths with `/` or `\\` — a single `\` is an illegal JSON escape.)
- **Metadata saved** with every image: PNG text chunk + EXIF (jpg/webp) + `.json`
  sidecar — prompt, negative, seed, steps, guidance, size, model, LoRAs, **applied
  style names**, and the **sampler/schedule**. **Dated, unique filenames** (date +
  tag + seed + size).
- **`config.txt`** for all defaults + the Ollama instruction strings.
- **Reference (Omni)** native multi-image compose: code ready, UI hidden until the
  Z-Image Omni/Edit model ships.

Tabbed Gradio UI + scriptable CLI + persistent server (`--serve`).

> **CLI cheat sheet:** see **[README_CLI.md](README_CLI.md)** for one-block examples of
> every mode (txt2img, upscale, LoRA, Vision Mix, Remove BG, Reframe, Face Swap, server).

### Launchers (Windows)

| Script | What it does |
|---|---|
| `run.bat` | Standard local launch (127.0.0.1:7860). |
| `xyz_example.bat` | Ready-to-run **X/Y/Z grid** CLI example (`xyz_example.bat "your prompt"`) — 2×2 Steps × Guidance, prints the sheet path. Unix: `xyz_example.sh`. |
| `boot_check.bat` | **Smart boot diagnostic**, any GPU (RTX 50xx/40xx/30xx/20xx…): driver, and — the decisive check — whether the installed torch build actually has kernels for your card's `sm_XX`. That is what catches *"RTX 50xx + non-cu128 torch"* (`WinError 127 torch_cuda.dll`) **before** the app crashes, with the exact fix to run. Then reports VRAM and recommends CPU offload / tiling / resolution for *your* card, checks the diffusers pipelines and lists your real model folders (read from `config.txt`, not hardcoded). `--no-run` diagnoses without launching. **Offers GitHub updates first**: an `[UPDATE]` step lists the new commits and asks `Y/N` — no answer in 20 s means N, so the app never updates on its own. It is offered only when the update touches none of your local changes (see below). `--no-update` (or `CRISPZ_NO_UPDATE_CHECK=1`) skips it. |
| `boot_check_lan.bat` / `boot_check_web.bat` | Same diagnostic, then **LAN** (`0.0.0.0`) or **Cloudflare tunnel**. **Set a login first**: `"auth": "user:password"` in `config.txt` (or `--auth` / `CRISPZ_AUTH`) shows a login page and gates every route — without it, anyone with the URL can generate and browse/delete your images (see `SECURITY.md`). |
| `update.bat` / `update.sh` | **Update after a GitHub pull**: refuses a `git pull` that would touch a file you modified or overwrite a file present outside git (other local changes — `config.txt`, tests, untracked folders — are kept), reinstalls dependencies **only if the requirements file changed**, warns if `torch` was swapped (a transitive resolve can replace a `+cu128` build with a CPU wheel), re-runs the hardware check, verifies the app still imports, and lists **new config keys** added to `config-sample.txt` (your `config.txt` is never overwritten). `--no-pull` / `--force-deps` / `--shared`. |

They set `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` (Gradio reads them) and call `run.bat`.

**Updates at boot.** `boot_check.bat` (and its `_lan` / `_web` wrappers) fetches from
GitHub before the diagnostics (20 s at most: offline, it says so and moves on). With new
commits, it lists up to eight of them and asks `Y/N`; **Y** runs `update.bat` (pull,
dependencies only if the lock changed, torch and pipeline checks), then the boot goes on
with the new version. It offers an update only when it is safe (`_update_check.py`):

- none of the incoming commits touches a file you modified here — git would refuse;
- none adds a file already present here outside git — git would **overwrite** it without
  a word if it is ignored, and `tests/` is;
- your branch has no local commit missing from GitHub.

Otherwise it names the files in the way, starts the app untouched, and you commit or
stash them before running `update.bat`. Changes elsewhere (`config.txt`, your own tests,
a `wildcards/_backup-*` folder) never block: the pull keeps them.

**Cloudflare (private):** the web launcher reads `cloudflare.local.bat` (your tunnel
name/port) — this file is **gitignored**, never committed. Copy
`cloudflare.local.bat.example` to `cloudflare.local.bat` and fill it in. Leave
`CF_TUNNEL` empty for an ephemeral `*.trycloudflare.com` quick tunnel (no personal
config). Needs `cloudflared` (`winget install --id Cloudflare.cloudflared`).

> Roadmap status: **Phase 3** (FaceSwap) is implemented and works. **Phase 2**
> (Omni multi-reference) is coded but **its UI stays hidden** until a Z-Image
> Omni/Edit model is released (none yet) — use **img2img** for a reference image
> in the meantime. ControlNet / Inpaint are next. See the parent crispz repo for
> the upscale internals.

## Configuration (`config.txt`)

All defaults and the Ollama prompt strings live in a JSON config. The repo ships a
generic **`config-sample.txt`**; copy it to **`config.txt`** (your local copy,
gitignored) and edit that:

```bash
cp config-sample.txt config.txt    # Windows: copy config-sample.txt config.txt
```

Load order: `config.txt` → `config-sample.txt` → built-in defaults. See
**`config_modification_tutorial.txt`** for every key (filename pattern, Ollama
prompts, the Omni / FaceSwap model paths, etc.).

## Styles, Describe & Improve (Ollama)

- **Styles** tab (Advanced): 277 Fooocus/SDXL styles, a **search** box and a
  **thumbnail preview** gallery. Selected styles wrap your prompt and merge their
  negatives. (Sample thumbnails live in `styles/samples/`, local only.)
- **Third-party style catalogs** (`tools/omniforge_import.py`): imports a ComfyUI style
  pack into crispz's own systems, so the custom node is never needed. Built for
  *OmniForge Krea2 MegaStyles* (CivitAI 2793545): 1500 style recipes become 12
  `styles/omniforge_<family>.json` files in the picker, and its ~17.5k structured records
  (locations, events, creatures, protagonists, villains, costumes, props, cameras,
  palettes, weather...) become 45 `of-*.txt` wildcards. The wildcards reproduce the
  node's own random-style modes, except reproducible per seed and replayable from the
  sidecar:

  ```
  ... both facing one another, __of-style__, __of-palettes__, shallow depth of field
  ```

  The pack is written for Krea 2, but a style recipe is plain English, so it carries over
  to Z-Image; what does not carry over is the look, so render your own previews rather
  than copying another fork's.

  It writes to the wildcard folder the app actually reads (`wildcards_dir`, which may
  point at another crispz fork — so the `of-*.txt` files may already be there), not
  blindly to `./wildcards`. The **converted data is not versioned** — that pack is
  `allowDerivatives=False, allowNoCredit=False`, so `styles/omniforge_*.json` is
  gitignored (the wildcards already were) and only the importer is committed. Credit the
  pack's author for anything you publish from it.

  ```powershell
  .venv\Scripts\python tools\omniforge_import.py --src "<unpacked pack>" --dry-run
  ```

  A **`OmniForge balanced random` preset** (`presets/`) reproduces the node's *Balanced
  Random Families* mode: `__of-style-balanced__` is a nested wildcard that draws one of
  the 12 families uniformly, then a style inside it, so no family drowns the others the
  way a flat draw over 1500 does. It sets only the prompt and the negative, so model,
  size and steps stay as they are.
- **Style hover previews** (`tools/style_thumbs.py`): the Styles tab already shows a
  thumbnail on hover (`build_ui()` maps each name to `styles/samples/<stem>.jpg`), but
  that folder ships empty and an imported catalog has no upstream thumbnail pack. This
  renders them: one FIXED subject and one FIXED seed through every style, so the preview
  shows the style's effect and nothing else. Small and few-stepped — a preview, not a
  render — and **incremental**, so Ctrl-C and re-run resumes.
  `tools/style_sheet.py` then assembles a labelled contact sheet from what is already
  rendered (no GPU, so it can run during the batch), spreading its selection across a
  family rather than taking the first N — which would be N variants of one era.

  **The offload mode decides the cost.** Measured on an RTX 5090 with the Krea 2 fork
  (512px, 8 steps): ~50 s/img with the default `model` offload against **~4.3 s/img**
  with `CZ_OFFLOAD=none`, i.e. ~20 h versus ~1 h 50 for 1500 styles. With `model` the
  denoise loop is only ~11 s of the 50 — the rest is moving the transformer across PCIe
  on every call. Those are Krea 2's numbers, not Z-Image's: the *ratio* carries over, the
  absolute rate does not, so measure with `--limit 5` first. `none` also skips the auto
  VRAM test, and on a card too small it spills silently (50-100x slower, no error) — read
  the printed rate on the 2nd or 3rd image before walking away.

  ```powershell
  $env:CZ_OFFLOAD="none"; .venv\Scripts\python tools\style_thumbs.py --filter "OF "
  ```

  `styles/samples/` is gitignored, so the renders stay local. Note that the thumbnail
  stem is now sanitized (`style_sample_filename`): the legacy Fooocus rule left `:` and
  `&` in the file name, and `:` is illegal on Windows — imported styles could never have
  had a preview. The legacy stem is still tried first, so the existing 277 Fooocus
  samples keep working.
- **Describe** (Input Image → Describe): turns an image into a prompt with an Ollama
  **vision** model (detected when the page loads, vision-only list, the last one picked
  is remembered), or with the **caption model** when Ollama is off or fails.
  **Prompt AI → Describe style** sets what the model is asked for:

  | Style | For |
  |---|---|
  | **Prompt (prose)** (default) | rebuilding the image: medium and style first, then subject, clothing, pose, setting with positions, camera, lighting, palette, era, mood; a sign or title quoted once |
  | Prompt (tags) | a comma-separated tag list, most important first |
  | Photo (technical) | shot size, lens, depth of field, lighting setup, grading, grain |
  | Art & style | medium, technique, line work, palette, movement |
  | Composition & layout | where everything sits: planes, left/right, horizon, framing |
  | Character sheet | the main character, head to toe, to draw it again |
  | Text & typography | every legible line quoted, with its font, size, color and place |
  | Dataset paragraph | a training caption: subjects, objects, setting, era, medium, style, then the aspect ratio (after Captionz) |
  | Short caption | one sentence |

  **Length** goes from 60 to 300 words, and the accordion under it shows the exact
  instruction sent. A personal `ollama_describe_prompt` in `config.txt` adds a *Custom
  (config.txt)* style. *Prompt (prose)* is the measured one (2026-09-11, Agents-A1-4B and
  muse-glimmer, each description regenerated by crispz-klein at the same seed): naming the medium
  first keeps a drawing a drawing, and a quoted text comes back clean only when it is
  given in one piece; asking for the era (measured 2026-09-12) raised the portrait's
  fidelity from 0.54 to 0.65 on both models. The other styles follow the same rules. A small vision model
  (Agents-A1-4B, 3.3 GB) describes in 1-5 s next to the image model; a 28B one
  (muse-glimmer, ~21 GB) is richer but needs the GPU to itself.
- **Improve prompt**: rewrites the current prompt richer, same subject and intent, no
  generic filler. The input **format** is detected in code and kept: a tag list stays a
  tag list, prose stays prose (`ollama_improve.format`: auto | tags | prose | off). The
  `{a|b|c}` variant groups and `__wildcards__` are protected; the console says so if a
  model drops them anyway.
- **Improve negative**: expands and tidies the negative prompt, keeping every term
  already there. On an **empty** box it starts from a standard negative
  (`ollama_improve.default_negative`); if Ollama is down, that negative is inserted as
  is, with a warning.
- **Directives**: the small **✎** button next to each Improve opens a box for your own
  instructions for ONE rewrite ("more cinematic, under 60 words, in French"); they win
  over the built-in rules and are never saved. The plain Improve button still works in
  one click.
- **Model**: Advanced → **Prompt AI** → *Improve model* lists **every** installed model
  (a text model is enough). Empty = `ollama_improve.model`, else the first installed
  model.
- **Without Ollama** Improve does nothing and says why (Ollama stopped, no model, empty
  answer from a reasoning model) — the text is left untouched.
- **Config** (`config.txt`): the `ollama_improve` block — `enabled`, `endpoint` (empty =
  the Ollama URL), `model`, `timeout`, `temperature`, `keep_alive` (0 = unload right
  after the answer, the GPU is shared with generation), `positive_instruction`,
  `negative_instruction`, `default_negative`, `format`. A custom `ollama_improve_prompt`
  is still honored. The Ollama transport uses `127.0.0.1` (a `localhost` URL is
  rewritten) and ignores system proxy variables.
- **Caption model** (Prompt AI): the Describe fallback and the **Auto-describe** toggle
  in Inpaint / Outpaint. `blip-large` (default, richer) · `blip-base` (lighter), local,
  downloaded on first use — or `ollama:<model>`, one of your Ollama vision models (listed
  once Ollama is detected): pick a small one, it runs right before the image model; BLIP
  takes over if Ollama fails. Set by `caption_model` in `config.txt` too.
- Ollama calls send `ollama_num_ctx` (8192) and cap answers at `ollama_num_predict` (700
  tokens); Describe runs at `ollama_describe_temperature` (0.3). A Modelfile default
  context can be 131 072: twice the VRAM for nothing.

## Using a reference image (multi-reference status)

**Available now — img2img.** To guide generation with a reference image, use
**Input Image → Upscale or img2img** (uncheck "ESRGAN upscale" for a pure
img2img refine). One reference image + your prompt.

**Available now — Vision Mix.** Input Image → **Vision Mix** tab: drop up to 4
references, then either *"Vision Mix → prompt"* (fills the prompt) or
*"Vision Mix & Generate"* (one click: blend + generate). A vision model captions
each image and the LLM merges them into ONE prompt (e.g. person + outfit +
setting). Needs Ollama with a real vision model (llava, qwen-vl, …) set in
Advanced → Prompt AI. The merge instruction is `ollama_compose_prompt`, and
`ollama_vision_blocklist` hides models that wrongly claim vision — both in
`config.txt`. Vision Mix blends ideas/style, not exact pixels (that's what the
true Omni model, kept for later, will do).

**Multi-reference compose (person + outfit, etc.)** needs a model that can read
several reference images. The options and their status for Z-Image:

| Approach | Status for Z-Image |
|---|---|
| **Omni** (`ZImageOmniPipeline`, native multi-ref) | code ready; **model not released** (Z-Image-Omni-Base / Z-Image-Edit "coming soon") |
| **ControlNet** (`ZImageControlNetPipeline`) | pipeline exists; **no Z-Image ControlNet model yet** |
| **IP-Adapter** (what Fooocus uses for image prompts on SDXL) | **none for Z-Image yet** |

Fooocus's "Image Prompt / multi-reference" relies on **IP-Adapter + ControlNet**,
which are SDXL-family components — they don't apply to Z-Image. So for Z-Image the
only reference path today is **img2img**; true multi-reference waits on the models
above.

### Reference (Omni) — hidden until a model exists

The **Reference (Omni)** tab is **hidden by default** (no usable model). The code
is in place: once a Z-Image Omni/Edit model ships, set it in `config.txt`
(`"zimage_omni_model": "<HF repo or local diffusers folder>"`) **and restart** —
the tab appears and multi-reference works. Use **Models → Check Omni availability**
to see if it has been released.

When it runs, it runs like txt2img: **Image number** makes a batch (each image with
seed + i, variants and wildcards drawn per image), **Upscale after generate** chains
each image through ESRGAN + refine, and the face / hand **detailer** runs on the final
image.

## Job queue

Queue several generations with different settings and run them unattended.

- **`+ Queue`** (under the prompt area) freezes a complete snapshot: every Generate
  setting **plus the current model state** (checkpoint/transformer, LoRAs + weights,
  sampler/schedule). Jobs are self-contained — you can change the model afterwards, each
  job restores its own. The button shows the pending count.
- **Job queue panel** (accordion): labeled list, select a job, **Up / Down / Remove /
  Clear**, then **`Run queue`** to execute in order (normal progress bar, history and
  file saving as usual).
- **Stop = pause**: the current job is interrupted, remaining jobs stay queued; press
  `Run queue` to resume. A failed job logs `[crispz][queue] …` and the queue continues.
- VRAM purge between jobs happens **only** when the model actually changes (the existing
  model-cache invalidation does the work — zero cost for same-model series).
- Config (`config.txt`): `"job_queue": {"enabled": true}`. Set `false` to remove the
  panel entirely (no components created, zero cost).
- v1 limits: in-memory queue (cleared on page reload), sequential execution.

## X/Y/Z grid

Compare parameter variations side by side on an annotated contact sheet.

1. Open **X/Y/Z grid** (accordion under the Job queue), pick the **X axis** (and
   optionally Y and Z) and type the values, comma-separated — quotes protect commas
   (`"red, bright", blue`). The field's placeholder adapts to the chosen axis, and the
   **`⤵ suggest`** button pre-fills it (app lists for closed choices, calibration values
   for numeric axes) — it never overwrites what you already typed.
2. **Build grid → queue**: every combo becomes a job in the Job queue (validated first:
   numbers cast, closed lists matched case-insensitively — `uni` resolves to `unipc` —
   combo count capped by `max_jobs`).
3. **Run queue**. When the grid has run, one **annotated sheet per Z value** (X in
   columns, Y in rows, 512 px cells, missing cells drawn as placeholders) is saved under
   `<output>/xyz_<timestamp>/` and appended to the result gallery. Pause/resume keeps the
   collected cells, so the final sheet is complete.

Axes: `Checkpoint`, `Sampler`, `Schedule`, `Steps`, `Guidance`, `Seed`, `ESRGAN model`,
`Factor`, `Denoise`, `Tile`, `Refine tile`, `LoRA` (swap the file in LoRA slot 1),
`LoRA + weight` (swap file *and* weight), `LoRA weight` (all active LoRAs),
`Performance` (applies the preset), `Prompt S/R` (first value = search term, then its
replacements; the term must exist in the prompt).

**Comparing LoRA epochs.** The `LoRA` axis swaps the *file* in slot 1 while keeping the
weight you set in the Models panel — what you want when the same LoRA was trained over
several epochs, or re-uploaded as several CivitAI versions. Hit **`⤵ suggest`** to drop
the full list of available LoRAs into the field, then delete the ones you don't want to
compare. Names match like every other closed list: any unambiguous fragment works, so
`e000020` is enough — an ambiguous or unknown one is rejected at **Build** time, not
mid-series. `None` is a valid value for a LoRA-free control cell, and other active slots
are left untouched. `LoRA + weight` varies both at once, written `name:weight`
(`ollie_e10:0.6, ollie_e20:0.9`) — the suggest button pre-fills each entry with the
current weight, so you only edit the numbers. Cell labels show the base name without
extension, trimmed from the *left* so the `_e000020` suffix that tells your epochs apart
stays visible.

Config (`config.txt`): `"xyz_grid": {"enabled": true, "max_jobs": 100, "thumb": 512}` —
requires `job_queue`; `enabled=false` removes the panel entirely.

Also available from the CLI: `--txt2img --xyz "Steps=4,8,12" --xyz "Guidance=0, 3.5"`
(see README_CLI.md) — same axes and validation, Ctrl+C assembles a partial sheet.

## Variants `{a|b|c}` (prompt and negative)

A prompt can carry *dynamic prompts* variant groups: one option is picked per image.

```
{a|b|c}            one option, picked at random (seed-bound) or in order
{a|}               an empty option: one chance in two of nothing
{2$$a|b|c}         two distinct options, joined with ", "
{1-3$$a|b|c}       between one and three options
{2$$ and $$a|b|c}  custom separator between the picked options
{a|{b|c}}          groups nest, innermost first
```

- **Seed-bound**: same seed, same prompt, same picks. Each image of a batch has its own seed (base + i), so a batch explores the options. A prompt **without** any group makes no random draw: existing prompts and seeds give the same image as before.
- **In order**: the *Read wildcards in order* checkbox (config `wildcards_in_order`) applies to groups too. Image *i* of the batch takes option *i % n* (with CLI `--xyz`, *i* is the cell number).
- **Before `__wildcards__`**: groups resolve first, so a placeholder written in an option that is not picked is never read. A wildcard line may itself contain groups.
- **Negative prompt**: expanded too, with its own draw (editing the positive does not change the negative picks).
- **Where**: UI **Generate** (txt2img, img2img, Reference (Omni)), the **Inpaint / Outpaint** tab, the **job queue** and the **X/Y/Z grid** (the *Prompt S/R* axis works on the raw text, groups included), the **CLI** (`--prompt`, `--negative`, `--xyz` per cell, `--serve`), the **`czp` protocol** and **comic panels**. A style `{prompt}` placeholder is never taken for a group (a group needs a `|` or a `N$$` prefix).
- **`<lora:...>` tags** are read on the expanded text: a tag inside an option only applies when that option is picked (UI, CLI, `--serve`, `czp`).
- **Comic panels**: groups in a panel text, a casting description or negative, the style or the mood resolve **before** the `@Name` substitution. `{@Lea|@Sam} waits in the rain` cites ONE character: only its refs, LoRAs and negative are used. Such a panel gets a concrete seed stored in `project.json` at its first render, so a re-render and the detail pass keep the same picks.
- A seed `-1` is resolved to a concrete value **before** expanding (Omni, the Inpaint tab, the CLI and `czp upscale` included), so the picks are replayable and the seed is written to the metadata. The metadata stores the **expanded** prompt.
- The console logs every expansion: `[crispz][Variants] a {red|blue} car -> a red car`.

## Tag autocomplete (prompt fields)

Suggestions appear under the caret while typing in the **prompt** and **negative**
fields (from 2 typed characters in the current comma-delimited token).

- **Keys**: ↑/↓ navigate · **Tab / Enter** insert · **Escape** close · click works too.
  Inserted tags get underscores replaced by spaces; `__wildcard__` entries are kept
  verbatim.
- **Sources**: the CSVs in `tag_autocomplete.sources` are downloaded **once** into
  `tags/` (atomic, with console progress). Drop any extra `.csv` in `tags/` to add a
  source — rich format `name,category,count,"alias1,alias2"` or one word per line.
  Your **wildcards** are merged in as `__name__` entries with top priority. Aliases
  match too (shown alongside the tag).
- **Performance**: the index is built once in the browser (popularity sort, dedup,
  2-char prefix buckets, early exit at `max_results`). Timings are logged in the
  browser console: `[tagac] ready in N ms` and a rolling per-keystroke average.
- Config (`config.txt`):
  `"tag_autocomplete": {"enabled": true, "max_results": 8, "sources": [<urls>]}` —
  `enabled=false` downloads nothing and injects no script (zero cost).

## Inpaint / Outpaint (Advanced tab)

One tab with three modes. The image editor, prompt, **Steps** (from the model
Performance) and **Strength** are shared across modes:

- **Brush (inpaint)** — paint a mask over the area to change, describe the result in the
  prompt, run. Brush size is set from the editor toolbar (click the brush icon).
- **Expand sides (outpaint)** — check **Left / Right / Top / Bottom** (or **Center** for
  all four) to grow the canvas ~30% per side; Z-Image fills the new borders.
- **Reframe (ratio)** — pick a target aspect ratio + **Contain** (keep the whole image
  and fill the borders) or **Cover** (crop to fill).

All modes are bounded to the model's **~1 MP sweet spot** (no pixel blow-up). Border
fills use a **blurred-edge init + feathered seams** so new content matches the original's
colors, and the unmasked area keeps its full resolution.

Tips for clean outpaint/reframe:

- **Describe the result** in the prompt (the full outfit/scene). **Auto-describe** runs
  automatically when the prompt is empty (the caption model: local BLIP, or an Ollama
  vision model) to keep the fill coherent with the center — or check it to also prepend a description to your prompt.
- **Strength** ~0.65–0.8 blends best (keeps the edge colors); ~1.0 adds more new detail
  but a more visible transition.
- **Harmonize** (checkbox) runs a light final img2img refine over the whole result to
  unify grain/light and remove any remaining "added zone" look.
- The caption model is set in **Prompt AI → Caption model** (`blip-large` /
  `blip-base`, or `ollama:<model>`).

## Face Swap — post-process  *(Phase 3, optional)*

Input Image → **Face Swap** tab: a source face + “Apply face swap to result”.
Works on any mode (txt2img / img2img / omni). The installer sets up the deps by
default (`insightface` + `onnxruntime-gpu`); skip with `install.bat --no-faceswap`,
or install manually:

```bash
.venv/Scripts/python -m pip install -r requirements-faceswap.txt
```

and an **inswapper model**: drop `inswapper_128.onnx` in the `faceswap/` folder
(auto-detected), or set `faceswap_model_path` / `faceswap_model_url` in `config.txt`.
The face-detection model (buffalo_l) downloads automatically on first use. If the
dep/model is missing, the run still succeeds and the report says `faceswap skipped`.

> The inswapper weights are not redistributed here (license). Get them from a
> Hugging Face mirror, e.g. `ezioruan/inswapper_128.onnx`. Local model files
> (`faceswap/`, `*.onnx`) are gitignored.

### Blending quality

inswapper produces a **128 px** face and insightface pastes it back through a plain
**rectangle**. That rectangle is blind to what is in front of the face: a hand, food,
a microphone or a strand of hair falling over the mouth gets painted over by the
generated pixels. crispz-studio therefore does its own compositing, with four passes
you can toggle under *Face Swap → Blending quality* (all on by default):

| Setting | What it fixes | Model (auto-downloaded) |
|---|---|---|
| **Occlusion mask** | objects *in front of* the face are preserved | `dfl_xseg.onnx` |
| **Face-region mask** | no bleed onto hair, neck, clothes, background | `bisenet_resnet_34.onnx` |
| **Colour match** | skin tone / exposure differences between source and target | — |
| **Restore** | the soft 128 px swap, re-synthesised at 512 | `codeformer.onnx` or `gfpgan_1.4.onnx` |

The occlusion mask is the important one: without it, any shot where something touches
the face comes out broken around the mouth. Each model is fetched once into `faceswap/`
and can be pointed elsewhere via `faceswap_occluder_path` / `faceswap_parser_path` /
`faceswap_codeformer_path`. If one is unavailable the pass is skipped with a log line —
the swap still runs. Total cost is about **90 ms per face** on GPU.

The enhancer is `codeformer` by default (`faceswap_restore_model`); its
`faceswap_restore_fidelity` goes from 0 (maximum detail, more generative) to 1 (maximum
fidelity to the swapped pixels) — 0.5–0.7 suits a 128 px swap. GFPGAN ignores it.

> **Not the same thing as Fooocus's “FaceSwap”.** Fooocus conditions the *diffusion*
> on a face embedding (IP-Adapter face), so the whole image is generated coherently and
> occlusion can never break — but the identity is only approximate, and it cannot be
> applied to an existing image. The swap here transfers the *exact* face as a
> post-process. Different trade-offs, not a better/worse pair.

### Where the swap runs, and what it replaces

The swap is the **last** step of a render. The order is: generation (txt2img, img2img
or Reference (Omni)) → **Upscale after generate** → face / hand **detailer** → **face
swap**. It runs on every image of a batch, and each swapped image is saved as its own
file, tagged `faceswap`. Two consequences:

- **Turn the face detailer off when the swap is on.** The detailer re-renders faces at
  a larger size, then the swap replaces them anyway: the time is spent for nothing, and
  an identity the detailer drifted is not the one you asked for.
- **Every face found in the result is replaced** by the source face (the largest face
  of the source image). On a group shot, everyone gets the same face.

### One set of models for every crispz app

The five files are the same in every app of the family (about 1.43 GB in total):
`inswapper_128.onnx` (the swap), `codeformer.onnx` and `gfpgan_1.4.onnx` (restore),
`dfl_xseg.onnx` (occlusion mask), `bisenet_resnet_34.onnx` (face-region mask). If
another crispz app already has them, either copy its `faceswap/` folder into this one,
or point `faceswap_model_path`, `faceswap_codeformer_path`, `faceswap_restore_path`,
`faceswap_occluder_path` and `faceswap_parser_path` in `config.txt` to that folder, so a
single copy serves every app. A missing auxiliary model is fetched once from the
facefusion repository on Hugging Face; `inswapper_128.onnx` is never downloaded unless
you set `faceswap_model_url`.

## Try-on and casting: Reference (Omni) + face swap

Dressing a person with a garment from a product shot, or changing a head, needs the
**Reference (Omni)** tab, hidden here until an Omni/Edit model is set (see *Reference
(Omni)*). The method and the measured results live in the crispz-klein README
([Try-on and casting](https://github.com/mikecastrodemaria/crispz-klein#try-on-and-casting-reference-omni--face-swap)), where Omni runs on FLUX.2 Klein. The face swap
works here on its own, on txt2img and img2img renders: turn the face **detailer off**,
turn **Apply face swap to result** on, and the face of the source image replaces every
face of the render.

## Text -> Image

```bash
# Generate only
python app.py --txt2img --prompt "a serene mountain lake, cinematic" \
    --gen-width 1024 --gen-height 1024 --gen-steps 8 --seed 42 \
    --save-mode local --output-dir out

# Generate then upscale (ESRGAN + Z-Image refine)
python app.py --txt2img --prompt "portrait of an old fisherman" --upscale \
    --factor 2 --denoise 0.30 -m 4x-ClearRealityV1_Soft.safetensors \
    --save-mode local --output-dir out
```

In the UI, use the **Text -> Image** tab. Z-Image Turbo runs at `guidance 0` with few
steps (8 is a good default).

## Civitai / single-file Z-Image model

```bash
# Pass a .safetensors directly as the model (treated as the transformer)
python app.py --txt2img --prompt "..." \
    --zimage-model "D:/models/zimage_civitai.safetensors"

# Or keep an HF/diffusers base and override only the transformer
python app.py --zimage-transformer "D:/models/zimage_civitai.safetensors" ...
```

The single-file is loaded as the **transformer**; the **VAE + Qwen3 text encoder**
still come from the base repo (`Tongyi-MAI/Z-Image-Turbo` by default). Supported
formats:

| Format | How it loads | Memory |
|---|---|---|
| **BF16/FP16** `.safetensors` | direct (`from_single_file`) | full bf16 |
| **GGUF** (Q3..Q8, ComfyUI-GGUF export, arch `lumina2`) | `GGUFQuantizationConfig`, **stays quantized in VRAM** (offload forced to `model`) | real saving |
| **FP8 / FP8-scaled / INT8-scaled** (ComfyUI) | **dequantized to bf16 in RAM** at load | bf16 footprint (saving is disk-only) |
| **AIO bundle** (transformer + text encoder + VAE) | transformer keys extracted, base VAE/encoder reused | as per transformer dtype |

Still refused with a clear message: misfiled **LoRA** files, **SVDQuant/Nunchaku INT4**
(needs the nunchaku runtime), GGUFs of another architecture or with sd.cpp compact
tensor names, quantized checkpoints of a non-Z-Image architecture.

### Turbo vs Base (`--guidance`)

Z-Image comes in two flavors that need different inference settings:

| Model | Guidance (CFG) | Steps |
|---|---|---|
| **Z-Image Turbo** (distilled) | `--guidance 0` (default) | ~8 |
| **Z-Image Base** (full) | `--guidance 3.5-5` | ~20-28 |

```bash
# Turbo checkpoint
python app.py --txt2img --prompt "..." --zimage-model "D:/models/z-image-turbo.safetensors" \
    --gen-steps 8 --guidance 0 --save-mode local --output-dir out

# Base checkpoint (needs real CFG + more steps)
python app.py --txt2img --prompt "..." --zimage-model "D:/models/z-image-base.safetensors" \
    --gen-steps 24 --guidance 4 --save-mode local --output-dir out
```

Next to the **CFG guidance** slider there are two dropdowns, ComfyUI-style:

- **Sampler**: `euler` (native flow-matching, default), `unipc` (UniPC multistep) or
  `lcm` (LCM flow-matching — few steps, guidance ~0-1: suited to distilled/Turbo models).
  ComfyUI's `dpmpp_sde` is **not** available: it cannot take the custom sigmas the
  Z-Image pipeline imposes (and needs `torchsde`). ComfyUI's `simple` scheduler is the
  same thing as our default `sgm_uniform`.
  Both accept the pipeline's custom sigmas + dynamic shift. The diffusers DPM++ 2M /
  DPM2a schedulers reject custom sigmas, so they are **not available** for Z-Image
  (this is a diffusers limitation, unlike ComfyUI). An incompatible choice falls
  back to Euler.
- **Schedule** (the sigma schedule, = ComfyUI's "scheduler"): `sgm_uniform` (the
  native Z-Image linear schedule, default), `beta`, `karras`, `exponential`. These
  remap the sigmas on top of the model's dynamic shift. **`simple` is accepted as an
  alias of `sgm_uniform`** wherever a schedule is written (config, `--schedule`, XYZ
  axis) — it is the same curve under ComfyUI's name, so a CivitAI recipe copies over
  without translation. It is normalised back to `sgm_uniform` in metadata and presets.

Both apply to txt2img / img2img / inpaint (not Omni). CLI: `--sampler`, `--schedule`.
For a **Z-Image Base** checkpoint (e.g. Civitai), the typical recipe is CFG ~4-5,
~30 steps (Performance "Base CFG"), sampler `euler`, schedule `sgm_uniform` or `beta`.

## Switching models in the UI (Advanced → Models)

The **Z-Image checkpoint** dropdown is the single place to switch model. It merges,
in one list:

- the official base repos **`Tongyi-MAI/Z-Image-Turbo`** and **`Tongyi-MAI/Z-Image`**
  (pulled from Hugging Face on first use), then
- every single-file `.safetensors` **and `.gguf`** found in your **Checkpoints folder**
  **and** the optional **Extra checkpoints folder** (both merged into the same list),
  **subfolders included** — file your models as you like (`ZIB/`, `ZIT/`, …): a model in
  a subfolder is listed as `ZIB/model.safetensors [BF16 - 11.5 GB]`, a root file keeps
  its bare name. Caches (`.cache`, hidden folders) are skipped. Includes FP8/INT8
  "scaled" builds (dequantized at load, see above). The same holds for the **LoRA**
  folders: `Style/noir.safetensors` in the slots, `<lora:noir>` in the prompt.

What each choice does:

| You pick… | Effect | Performance preset (auto) |
|---|---|---|
| **Tongyi-MAI/Z-Image-Turbo** | full base repo (distilled) | **Turbo (8 steps)** |
| **Tongyi-MAI/Z-Image** | full base repo (needs real CFG) | **Base CFG (28 steps)** |
| a local `.safetensors` / `.gguf` | used as the **transformer** (VAE + Qwen3 encoder kept from the current base repo; FP8/INT8 dequantized, GGUF kept quantized) | from the model profile |

Switching the dropdown automatically syncs **steps, guidance and the Performance
radio**. The change is applied on the next **Generate**.

**Switching between two `.safetensors` (or clearing an override) reloads only the
transformer** — the VAE, the Qwen3-4B text encoder and the tokenizer stay in VRAM, so it
takes seconds instead of a full reload. Only picking a **different base repo** reloads
everything (its VAE/encoder genuinely differ). Same for LoRAs: they are hot-swapped, and
changing just a weight is instant.

Steps:

1. **Models → Checkpoints folder** (and, if you keep models elsewhere, **Extra
   checkpoints folder**) → **Refresh**. Both folders feed the single dropdown.
2. Pick an entry in **Z-Image checkpoint** — a base repo or a local file.
3. **Generate** → it loads with your selection.

### Community full-repo models (e.g. Juggernaut-Z-Image)

Some community models ship as a **full diffusers repo** but with an **incomplete
tokenizer** (only `tokenizer.json`), so loading them as the **base** fails. Load
just their **transformer** instead and keep the base components from Turbo:

1. **Models → "Transformer override (HF repo / diffusers folder)"** = e.g.
   `RunDiffusion/Juggernaut-Z-Image` → **Apply**.
2. Keep the **Z-Image checkpoint** dropdown on `Tongyi-MAI/Z-Image-Turbo` (provides
   VAE + Qwen3 encoder + tokenizer).
3. **Generate** (downloads the transformer once, ~12 GB).

CLI equivalent: `--zimage-transformer RunDiffusion/Juggernaut-Z-Image`.

Juggernaut-Z is a **Z-Image Base** fine-tune → set **Performance = "Base CFG"**
(guidance ~6, 25-45 steps). Tested working.

**Gotchas**

- Checkpoints must be **BF16/FP16**. FP8 / INT8-INT4 / GGUF / SVDQ (ComfyUI) variants
  do **not** load in diffusers and are **auto-hidden** from the checkpoint list (a line
  is logged: `checkpoint skipped (FP8 | INT8/INT4 quantized, ...)`). Pick the BF16 build.
- If the checkpoint is a **Z-Image Base** model (not Turbo), set **Performance →
  "Base CFG (28 steps)"** (guidance ~4, more steps), otherwise the result is flat.
- Verify what loaded with `run.bat --debug`:
  `[crispz] loading Z-Image transformer (single-file): …`.

**Persist the folders** (so you don't re-type them) in `config.txt`:

```json
"checkpoints_dir": "C:\\path\\to\\models\\Stable-diffusion\\Z-Image",
"checkpoints_extra_dir": "",
"loras_dir": "C:\\path\\to\\models\\Lora"
```

### Text encoder (swap)

**Models → Checkpoints → Text encoder** replaces the base repo's own text encoder, for
instance with an *abliterated* model of the same shape. Only the encoder changes: the
tokenizer, the VAE and the transformer stay the base repo's.

**Which encoder fits.** It must have the shape of the base repo's own encoder:

| Base (and its checkpoints) | Encoder it takes |
|---|---|
| Z-Image Turbo / Z-Image | a Qwen3-4B: `qwen3`, hidden size 2560, 36 layers |

Z-Image ships the public `Qwen/Qwen3-4B`, bit for bit the encoder of FLUX.2-klein-4B, so the
Qwen3-4B abliterations made for Klein fit Z-Image too (e.g.
`huihui-ai/Huihui-Qwen3-4B-abliterated-v2`). The **Omni** pipeline loads its own model and
keeps its own encoder. Env `ZIMAGE_TEXT_ENCODER`.

Anything else is refused **before it loads**, with the reason. GGUF files (made for
ComfyUI / llama.cpp) and single `.safetensors` files are refused too: the app needs the
transformers **folder** (`config.json` + weights).

**Downloading one.** An encoder from Hugging Face goes into the HF cache
(`%USERPROFILE%\.cache\huggingface\hub`), where the picker finds it. From the app folder,
with its venv (`import cz_core` makes the download use the app's own Hugging Face token):

```bat
.venv\Scripts\python -c "import cz_core; from huggingface_hub import snapshot_download; print(snapshot_download('owner/repo'))"
```

When the encoder sits in a **sub-folder** of its repo (next to GGUF files you do not
need), fetch that folder only by adding `allow_patterns=['the-folder/*']`.

A **gated** repo answers `403 … not in the authorized list` until you accept its terms on
its Hugging Face page, **with the account of the token the app uses** (`hf_token` in
`config.txt` / `preferences.json`, or `HF_TOKEN`): accepting with another account changes
nothing. A local folder works too: put it under `text_encoders\<name>\` next to your
checkpoints folder or its parent, or point `text_encoders_dir` at your own folder.

**Picking it.** The list offers *Default*, the folders found, and the encoders of the HF
cache that fit, marked *(HF cache)*. Pick one, or paste a folder path or a Hugging Face id
(`owner/repo`, or `owner/repo/subfolder`) and press Enter. The status line confirms, and
the model reloads on the next run. Encoders of the cache that do **not** fit the current base are named under the
list with the reason, and the list follows a model change. **Refresh encoders** rescans after a download.

**What is recorded.** An image made with a replacement encoder carries its name in the
metadata (folder name or Hugging Face id, never a local path) and in the A1111
parameters; an encoder asked for but set aside at load time is recorded as not applied.
The queue keeps each job's encoder, and *Default* survives a restart. Config:
`text_encoders_dir` and the encoder key(s) above.

### LoRA (up to 3, combinable)

**Models → LoRA**: set the folder → **Refresh** → pick **up to 3 LoRAs**, each with
its own **weight** (range **`-2..2`**, configurable via `lora_weight_min` /
`lora_weight_max`). A **negative weight inverts the LoRA's effect** — a "skinny slider"
LoRA at `-1` pushes the other way; `0` disables it. They are combined (`set_adapters`) on
the transformer (shared
by txt2img/img2img) and applied on the next run **without reloading the model** —
changing a weight is instant, swapping LoRA files takes ~1 s. Selecting LoRAs auto-fills their
merged **keywords / trigger words** (read from the file metadata); **Add to prompt**
appends them.

### LoRA in the prompt: `<lora:name:weight>` + CivitAI search

A LoRA can also be called **directly from the prompt** with the A1111 syntax —
`<lora:my_lora>` or `<lora:my_lora:0.8>` (UI, CLI `--prompt`, and the HTTP server). The
tag is **removed from the prompt before text encoding**, the file is looked up in the
LoRA folder (case-insensitive — file name, stem, or unique partial match, subfolders
included) and applied **on top of the LoRA slots** for that run (same file in a slot and
in the prompt: the prompt weight wins; no `:weight` = `default_lora_weight`, out-of-range
weights are clamped to `lora_weight_min..lora_weight_max`). Remove the tag and the LoRA
is gone on the next run — slots are untouched.

**If the file is not found locally, nothing is generated** — you get the missing name and
a pointer to **Models → 🧩 LoRA → 🔎 Search CivitAI** instead of a render that silently
ignored your LoRA. That panel searches CivitAI **by name** (the missing name is
pre-filled), lists every version with its **base model** (Z-Image first — untick
*Z-Image only* to see the others), and **⬇ Download** drops the file into the LoRA
folder with a **SHA256 check** (streamed, corrupted downloads are deleted), then fetches
the preview + trigger words like the Asset Browser's 🔎 button. The slot dropdowns
refresh automatically. Gated/NSFW files may need the **CivitAI API key** (Advanced tab).
Set `prompt_lora_tags` to `false` in `config.txt` to disable the parsing (tags are then
stripped from the prompt but never applied).
Inside a `{a|b}` variant group, a tag only applies when its option is picked (see *Variants*).

## Disabling the upscale (pure txt2img / pure img2img)

- **txt2img only** (no upscale): the default. Don't pass `--upscale` (CLI), or leave
  the "Upscale after generation" checkbox off (UI).
- **img2img only** (refine without ESRGAN enlargement): `--no-esrgan` (CLI), or
  uncheck **"ESRGAN upscale"** in the Image -> Upscale tab. The Z-Image refine runs
  on the input at its native size.
- **ESRGAN only** (fast upscale, skip the slow refine): `--no-refine` (CLI, shortcut
  for `--denoise 0`), or uncheck **"Refine (img2img)"** in the Image -> Upscale tab.
  The two stages are independent toggles: the diffusion refine runs at the *upscaled*
  resolution, so it is the slow part — turn it off when you just want a clean enlarge.

```bash
# img2img only: Z-Image refine on the input, no enlargement
python app.py --cli -i in.png --no-esrgan --denoise 0.30 --save-mode local --output-dir out

# ESRGAN only: fast upscale, no diffusion refine
python app.py --cli -i in.png -m 4x-ClearRealityV1_Soft.safetensors --no-refine \
    --factor 2 --save-mode local --output-dir out
```

---

## Installation

### Requirements

- Python 3.10+
- PyTorch **already installed** with your CUDA build (the project targets
  PyTorch 2.7+ / CUDA 12.8). **NEVER reinstall torch** from this project; it
  aligns with your existing environment.
- An NVIDIA GPU with >= 8 GB VRAM is recommended. RTX 5090 tested in native BF16,
  whole-image up to 2048px without trouble.

### Provided install scripts

```bash
# Linux / macOS / WSL
./install.sh
./run.sh           # Gradio UI + hardware detection
./cli.sh           # interactive CLI with preferences

# Windows
install.bat
run.bat
cli.bat
```

The install scripts:
- find a base Python that already has PyTorch (never touch torch),
- by default create a **`.venv` virtual environment with
  `--system-site-packages`**: it **inherits your system torch/CUDA** (no torch
  reinstall) while **isolating crispz's own deps** (diffusers, gradio, spandrel)
  from your global Python,
- automatically uninstall a broken `xformers` (built for the wrong torch
  version -> DLL load error when diffusers loads),
- install the other deps from `requirements.txt`,
- verify that `ZImageImg2ImgPipeline` loads,
- create the `upscale_models/` folder.

`run.sh` / `cli.sh` (and the `.bat`) automatically use `.venv` if it exists.

### venv or not: the `--no-venv` flag

The venv is the default (keeps your global Python clean). To install/run directly
on the current interpreter instead (the old behavior), pass `--no-venv` (or
`--system`) to any script:

```bash
./install.sh --no-venv      # install on the current Python
./run.sh --no-venv          # run on the current Python
```

```bat
install.bat --no-venv
run.bat --no-venv
```

If venv creation fails, the scripts fall back to the current Python automatically.

Equivalent manual install (no venv):

```bash
pip install -r requirements.txt
```

### Known environment pitfalls

- **Incompatible `xformers`.** If an `xformers` version is installed but built
  for a different torch (e.g. `xformers` for torch 2.9 while you have torch 2.8),
  diffusers crashes with `DLL load failed while importing _C` when loading the
  VAE. Fix: `pip uninstall xformers`. The native SDPA in torch 2.7+ is enough.
- **`transformers` too old.** `ZImageImg2ImgPipeline` loads an encoder that
  imports `Dinov2WithRegistersConfig`, available since transformers >= 4.49.
  The requirements pin this lower bound.
- **diffusers from git.** Z-Image is only in diffusers from source (not in the
  releases at the time of writing), hence the `git+...` in requirements.
- **Gradio pinned `<6`.** Gradio 6's Brotli middleware has an h11 bug that spams
  `Too little data for declared Content-Length` in the console when a response is
  interrupted (non-fatal, but noisy). Requirements pin `gradio<6` to avoid it.

---

## Configurable paths (ESRGAN_DIR + Z-Image)

Two paths are configurable, persisted in `preferences.json`. Resolution order on
each launch:

1. Environment variable (`ESRGAN_DIR`, `ZIMAGE_MODEL`)
2. `preferences.json` at the project root
3. Default: `./upscale_models` for ESRGAN, `Tongyi-MAI/Z-Image-Turbo` for Z-Image

Three ways to change them:

- **Gradio UI**: **Advanced → Models** tab. Pick the model in the **Z-Image
  checkpoint** dropdown (it reloads on next Generate), set the **Checkpoints /
  Extra checkpoints / ESRGAN** folders, then **Refresh ESRGAN** or **Save paths**
  (writes `preferences.json`).
- **CLI**: `--esrgan-dir <path>`, `--zimage-model <repo_or_path>`, `--save-paths`
  to persist (with or without `-i`).
- **Interactive CLI** (`cli.sh` / `cli.bat`): first prompt = ESRGAN folder +
  Z-Image model. Saved to `preferences.json` if you choose to keep them.

`zimage_model` accepts either an HF repo (e.g. `Tongyi-MAI/Z-Image-Turbo`) or a
local path to an already-downloaded `diffusers` folder.

## ESRGAN models

Drop at least one `.pth` or `.safetensors` into `./upscale_models`, or point
`ESRGAN_DIR` (env or prefs) at an existing folder.

A few useful picks:
- `RealESRGAN_x4plus.pth` (general)
- `4x-UltraSharp.pth` (sharp, versatile)
- `4x-ClearRealityV1_Soft.safetensors` (soft, good on portraits/scenes)
- `4xFaceUpDAT.pth` (portraits/faces)

`spandrel` detects the architecture and the scale (x2 / x4) automatically.

---

## Z-Image (first run)

No file to provide: on first launch, `diffusers` fetches the Z-Image transformer,
the VAE and the Qwen3-4B text encoder from Hugging Face, then everything is cached
locally. Subsequent runs are offline.

**Loading progress** — because the first load downloads several GB and then reads them
into VRAM, it can take minutes. The terminal shows a live one-line status
(`[crispz][load] Z-Image base... 45s | 3.2 GB in VRAM`, or `... (downloading / reading,
first run only)` before allocation starts) and the UI progress bar advances with it.
Turn it off or tune it in `config.txt`:
`"load_progress": {"enabled": true, "target_vram_gb": 14.0, "heartbeat_s": 2.0}`
(`enabled: false` loads directly with no monitor thread).

---

## Running

### 1) Gradio UI (default)

```bash
python app.py
```

UI at http://127.0.0.1:7860. It includes:

- **Before/after slider** (`gradio_imageslider`) that overlays source and result
  with a mouse cursor. Falls back to two side-by-side images if the component is
  not installed.
- **Timing report** under the image: ESRGAN, Z-Image refine, total, source path,
  save path.
- **"Save" section** with the same modes as the CLI.
- **Batch mode**: if you fill in "OR source folder", the uploaded image is ignored
  and the app processes the whole folder.

### 2) Scriptable CLI

```bash
# Single image, explicit settings
python app.py --cli -i my_image.jpg \
    --save-mode local --output-dir out --output-format png \
    -m 4x-ClearRealityV1_Soft.safetensors \
    --factor 2 --denoise 0.30 --steps 12 --tile 760 --overlap 32

# Batch over a whole folder
python app.py --cli -i ./my_images --save-mode local --output-dir out --output-format webp

# Save next to each source ("alongside" mode)
python app.py --cli -i ./my_images --save-mode alongside --output-format jpg

# Display only (no file written), just the timing on stdout
python app.py --cli -i my_image.jpg --save-mode display --denoise 0

# With a TSV log to track timings
python app.py --cli -i ./my_images --save-mode local --time-log runs.tsv
```

### 3) Interactive CLI with preferences

```bash
./cli.sh   # or cli.bat on Windows
```

Prompts for each setting (paths, models, source, pipeline, save, time-log) with a
default value from `preferences.json`. Offers to save the choices at the end of the
session.

## Presets (use cases)

A "Use case" dropdown in the UI (and `--preset` on the CLI) fills the settings for a
given scenario. On the CLI, any explicit flag overrides the preset.

| Preset | What it sets |
|---|---|
| `Custom` | Nothing (default). |
| `Photo (balanced)` | factor 2, denoise 0.30, 12 steps. |
| `Subtle (clean-up)` | factor 2, denoise 0.12, 16 steps. Stays very close to the input. |
| `Detailed (creative)` | factor 2, denoise 0.40, 16 steps. More invented detail. |
| `Portrait (faces)` | factor 2, denoise 0.22, 14 steps. |
| `4K (tiled)` | factor 4, tile 1024, overlap 64, `--cpu-offload model`. |
| `Low VRAM (8-12GB)` | ESRGAN tile 512, diffusion tile 1024, `--cpu-offload sequential`. |

```bash
python app.py --cli -i in.png --preset "4K (tiled)" --save-mode local --output-dir out
python app.py --cli -i in.png --preset "Detailed (creative)" --denoise 0.32   # flag wins
```

## Mapping UI <-> CLI <-> preferences.json

Every UI setting has a CLI flag and a prefs key:

| UI / interactive CLI | CLI flag | preferences.json | Default |
|---|---|---|---|
| ESRGAN_DIR | `--esrgan-dir` | `esrgan_dir` | `./upscale_models` |
| Z-Image model | `--zimage-model` | `zimage_model` | `Tongyi-MAI/Z-Image-Turbo` |
| Source image | `-i` (file or glob) | - | - |
| Batch source folder | `-i` (folder) or `--input-folder` | - | - |
| ESRGAN model | `-m` / `--model` | `model` | `4x-ClearRealityV1_Soft.safetensors` |
| Use-case preset | `--preset` | - | `Custom` |
| Upscale factor | `--factor` | `factor` | `2.0` |
| Denoise (strength) | `--denoise` | `denoise` | `0.30` |
| Skip refine (ESRGAN only) | `--no-refine` | "Refine (img2img)" checkbox (off) | refine on |
| Diffusion steps | `--steps` | `steps` | `12` |
| Prompt | `--prompt` | `prompt` | `""` |
| Seed | `--seed` | `seed` | `-1` |
| ESRGAN tile | `--tile` | `tile` | `760` |
| Overlap | `--overlap` | `overlap` | `32` |
| Sampler | `--sampler {euler,unipc,lcm}` | "Sampler" dropdown (next to CFG) | `default_sampler` (`euler`) |
| Sigma schedule | `--schedule {sgm_uniform,beta,karras,exponential}` (`simple` = `sgm_uniform`) | "Schedule" dropdown | `default_schedule` (`sgm_uniform`) |
| CPU offload (diffusion) | `--cpu-offload` | - | `none` |
| Diffusion tile (4K+) | `--refine-tile` | "Diffusion tile" dropdown | `0` = **Auto** |
| Diffusion tile overlap | `--refine-overlap` | - | `64` |
| Save mode | `--save-mode` | `save_mode` | `display` |
| Output folder | `--output-dir` | `output_dir` | `out` |
| Output format | `--output-format` | `output_format` | `png` |
| Time log (CLI) | `--time-log <file.tsv>` | `time_log` | (empty) |
| Save paths (CLI) | `--save-paths` | - | - |
| List models (CLI) | `--list-models` | - | - |
| VRAM peak on stderr (CLI) | `--report-vram` | - | - |
| Output path only (CLI) | `--print-output` | - | - |

Save modes:

| save_mode | Behavior |
|---|---|
| `display` | Writes nothing. UI renders the image + timing. CLI prints the report. |
| `local` | Writes to `output_dir`, resolved **relative to the project** if not absolute. |
| `alongside` | Writes to the **same folder as the source**. Requires a source path (CLI or batch folder). |
| `custom` | Writes to `output_dir` as-is (typically an absolute path). |

Default naming: `{source_name}_upscaled.{png|webp|jpg}`. On the CLI, `-o` accepts
a file (overrides auto naming), a folder (equivalent to
`--save-mode local --output-dir <folder>`), or is omitted (uses
`--save-mode` / `--output-dir`).

Full `preferences.json` example:

```json
{
  "esrgan_dir": "C:/path/to/models/ESRGAN",
  "zimage_model": "Tongyi-MAI/Z-Image-Turbo",
  "model": "4x-ClearRealityV1_Soft.safetensors",
  "factor": 2.0,
  "denoise": 0.30,
  "steps": 12,
  "prompt": "",
  "seed": -1,
  "tile": 760,
  "overlap": 32,
  "save_mode": "local",
  "output_dir": "out",
  "output_format": "png",
  "time_log": ""
}
```

## Timing report

`run()` returns (and prints / logs) the time of each stage:

- `esrgan` : stage 1 (Real-ESRGAN + Lanczos resize)
- `refine` : stage 2 (Z-Image img2img). 0s if `denoise <= 0`.
- `total`  : sum

crispz also prints `[crispz] ...` stage logs to **stderr** (loading ESRGAN, loading
or reusing the Z-Image pipeline, stage timings, per-tile progress). This fills the
otherwise-silent model-load gaps and tells you whether a run reloaded the pipeline or
reused the cached one. Silenced with `--quiet`; on stderr, so it never pollutes
`--print-output`.

The UI shows a Markdown block under the image. The CLI prints the report on
stdout (unless `--quiet`). With `--time-log <file>`, each run appends a TSV line:

```
<iso-timestamp>\t<src>\t<dst>\tesrgan=2.24s\trefine=1.87s\tmode=local\tfmt=png
```

---

## External integration (Fooocus, scripts)

Two flags make it easy to call crispz from another tool (separate process):

- `--print-output` : stdout contains ONLY the absolute path of each saved image
  (one per line), nothing else. The human-readable report is suppressed. This is
  the machine-parsable contract for retrieving the result.
- `--report-vram` : run VRAM peak on **stderr** (line `[VRAM] peak allocated:
  X.XX GB | peak reserved: Y.YY GB`). On stderr, so it does not pollute the stdout
  of `--print-output`. Used to size VRAM coexistence (e.g. with Fooocus).

```bash
# The caller reads the output path on stdout, VRAM on stderr
dst=$(python app.py --cli -i in.png --save-mode local --output-dir out \
    --print-output --report-vram 2>vram.log)
echo "upscaled image: $dst"
```

`--print-output` requires a save mode that writes a file
(`local` / `alongside` / `custom`). In `display` nothing is written, so nothing
is printed.

**Fooocus2026 Extra plugin** (`fooocus_extra.json`): the install steps mirror
`install.bat`, including Pillow 12.3.0 set with `--no-deps` after
`requirements.txt` (gradio's `pillow<12` bound pulls it back down during the
deps step; only 12.x fixes the image-decoding CVEs). That step carries
`"rerun_with_deps": true`, so the plugin manager replays it after every update
that reinstalls the dependencies.

---

## VRAM offload (`--cpu-offload`)

The Z-Image refinement pass is the heavy VRAM consumer. By default it runs fully
on the GPU. To shrink the peak (so crispz can coexist with another GPU app, e.g. a
loaded Fooocus), `--cpu-offload` streams the diffusion weights between RAM and GPU.
This is NOT quantization: weights stay BF16, they just move RAM <-> GPU. Requires
`accelerate` (already in `requirements.txt`). Available in the UI too (Tiling/VRAM
accordion) and on the CLI.

| Mode | What it does |
|---|---|
| `none` (default) | Everything in VRAM. Fastest, highest peak. |
| `model` | Offload per submodule. Good tradeoff: ~half the peak, similar speed. |
| `sequential` | Most aggressive, lowest peak, a bit slower. |

Measured (RTX 5090, source 832x1216 -> x2 = 1664x2432, denoise 0.30, 12 steps):

| Mode | Peak allocated | Peak reserved | Time |
|---|---|---|---|
| `none` | 28.48 GB | 32.35 GB (spills to shared RAM) | ~59s |
| `model` | 13.54 GB | 24.02 GB | ~52s |
| `sequential` | 9.20 GB | 9.22 GB | ~61s |

```bash
python app.py --cli -i in.png --save-mode local --output-dir out \
    --cpu-offload sequential --report-vram
```

**Recommended (32 GB card):**

- **2K output (<= ~2048 px):** `--cpu-offload model`. Fits in ~24 GB and is the
  fastest. `none` needs 32.35 GB and spills into Windows shared memory on a 32 GB
  card, which is slower.
- **4K+:** add `--refine-tile 1024` (diffusion tiling) on top of `--cpu-offload
  model` (or `sequential`). Whole-image at 4K OOMs.
- **Sharing the GPU with another app:** `--cpu-offload sequential` (~9 GB).

In the Fooocus Extra plugin the host SDXL model is unloaded before each call, so
crispz gets almost the whole card. `model` is still the best 2K pick because `none`
sits right at the 32 GB limit and spills.

---

## Speed (making img2img / upscale faster)

The img2img **refine** is the slow part of the upscale path because the diffusion
runs at the **post-ESRGAN** resolution (x2 = 4x the pixels, x4 = 16x). Levers,
fastest first:

- **Skip the refine** when you only need a clean enlarge: uncheck **"Refine
  (img2img)"** (UI) or `--no-refine` (CLI). ESRGAN alone is near-instant.
- **Refine before upscale**: check **"Refine before upscale (faster)"** (UI) or
  `--refine-first` (CLI). The diffusion runs at the *native* resolution, then ESRGAN
  enlarges -> the refine is ~4-16x faster (a touch less high-res detail). Default
  via `default_refine_first` in `config.txt`.
- **`--cpu-offload model`**: on a 32 GB card the x2 refine at ~2K *spills* into
  Windows shared memory in `none` mode (slow); `model` fits in ~24 GB with no spill
  and is actually **faster**. This is the single biggest fix if the refine crawls.
- **Fewer refine steps / lower denoise** (effective steps = `steps x denoise`).
- **Attention slicing is now per-pass, by resolution** (`attention_slice_above`, default
  1664 px): OFF for tiles / 1024-1536 (native SDPA attention = fast, like ComfyUI), ON
  only for whole-image 2K+ (caps the VRAM peak, avoids the shared-RAM spill). This is the
  big one for **tiled upscale** (`--refine-tile 1024`): slicing no longer slows the tiles.
- **`--cpu-offload none`** on a big card (5090): `model`/`sequential` stream weights
  RAM<->GPU every step (much slower); only use them when you actually lack VRAM. With
  `--refine-tile`, VRAM is already capped, so keep offload `none`.
- TF32 matmul is enabled on CUDA.

```bash
# Fast img2img + upscale: refine small, then ESRGAN to x2
python app.py --cli -i in.png -m 4x-ClearRealityV1_Soft.safetensors --refine-first \
    --factor 2 --denoise 0.30 --save-mode local --output-dir out
```

---

## Server mode (`--serve`)

For repeated upscales, the per-call model load (Z-Image + Qwen3-4B encoder) dominates
and makes timings very uneven. `--serve` runs a small HTTP server that loads the model
**lazily on the first request** and keeps it **warm**, then **frees the VRAM after
`--idle-timeout` seconds** of inactivity (so it can coexist with another GPU app).
Requires `fastapi` + `uvicorn`.

```bash
python app.py --serve --host 127.0.0.1 --port 7861 --idle-timeout 300
```

Endpoints:

| Method | Path | Body / result |
|---|---|---|
| GET | `/health` | `{status, device, pipe_loaded, offload, idle_timeout}` |
| GET | `/models` | `{esrgan_dir, models:[...]}` |
| POST | `/upscale` | JSON (`input` path + any setting, incl. `preset`) -> `{output, size, esrgan_s, refine_s, total_s}` |
| POST | `/unload` | Frees the VRAM now -> `{status:"unloaded"}` |

```bash
curl -s http://127.0.0.1:7861/upscale -H "Content-Type: application/json" -d '{
  "input": "in.png", "preset": "4K (tiled)",
  "save_mode": "local", "output_dir": "out"
}'
```

Measured benefit (RTX 5090, 2K): first call ~66s (cold, model load), next call ~46s
(warm). The model stays resident between calls until the idle timeout fires.

---

## Useful settings

| Setting | Advice |
|---|---|
| **Denoise (strength)** | 0.05-0.25 = subtle, stays very close to the input. 0.25-0.40 = creative, more detail injected. Beyond ~0.40, Z-Image starts to reinvent. At high denoise, a **detailed caption prompt** greatly improves coherence. |
| **Denoise + tiled refine (4K+)** | When the refine is **tiled** (4K, or auto-tiled above `auto_refine_tile_above`), each tile is re-diffused independently. The **global prompt describes the whole scene, not the tile** -> passing it to every tile makes the model redraw the subject (you get the teacup / butterfly repeated in several tiles). Two guards: (1) `refine_tile_prompt` -> per-tile prompt, **empty by default** so each tile only refines local detail (set to `"global"` for the old behavior, or a generic string like `"high detail, sharp focus"`); (2) `refine_tile_denoise_cap` (default **0.40**) caps the per-tile denoise as a safety net. Whole-image refine keeps your prompt and denoise (no duplication possible). |
| **Diffusion tile size (4K+)** | The dropdown defaults to **Auto**: below `auto_refine_tile_above` the refine runs on the whole image, and above it the tile size is **computed from the output size** to minimise the *tiled surface* (`tiles x tile^2`) - which is what the pass actually costs. Measured on an RTX 5090 at 4096x4096: the cost per pixel is flat from 768 to 1024 (1.78 / 1.83 / 1.79 us/px) and only climbs beyond (2.41 at 1536, 3.00 at 2048), so time follows the covered surface, not the tile size. The old fixed 1024 overflowed the grid (step 960 on 4096 -> the last tile is clamped and re-covers 832px instead of 64 = **1.56x** the image area); Auto picks 896 there (1.20x) -> **36.7s instead of 46.9s**, same 25 tiles and same 8 seams. Search is bounded to `[768, 1024]` (`auto_refine_tile_min` / `auto_refine_tile_max`): smaller tiles multiply seams and give the model less context, which visibly changes the render. Pick a fixed size in the dropdown, or set `auto_refine_tile` to an integer, to force it. |
| **Steps** | Effective steps ~= `steps * strength`. At strength 0.30, 12-16 steps give enough denoising steps. |
| **Guidance** | Fixed at 0.0 (Z-Image Turbo). |
| **Prompt** | Optional. Empty works very well if denoise <= 0.30. |
| **Factor** | ESRGAN runs at native x4, then Lanczos resizes to the requested factor. For a clean x2, the image goes through a raw x4. |
| **ESRGAN tiling** | 0 (whole image) on 24+ GB VRAM. 512-768 otherwise. Overlap 32 by default, increase if you see seams. |

The `_hw_check.py` script (called by `run.sh` / `run.bat`) detects your GPU and
gives recommendations based on VRAM, compute capability (BF16 available from
Ampere = CC 8.0), and the max image size for the diffusion pass.

---

## Reference settings

A reliable starting point (source ~832x1216 -> x2), model
`4x-ClearRealityV1_Soft.safetensors`, factor 2, denoise 0.30, steps 12,
tile 760, overlap 32:

```bash
python app.py --cli -i my_image.jpg -o out/my_image_upscaled.png \
    -m 4x-ClearRealityV1_Soft.safetensors \
    --factor 2 --denoise 0.30 --steps 12 --tile 760 --overlap 32
```

---

## High resolution (4K+): diffusion tiling

By default the Z-Image pass runs on the whole image. That is ideal up to ~2048px on
the long side; beyond that you exceed the training resolution (artifacts) and the
VRAM peak explodes.

`--refine-tile <px>` (0 = off) tiles the diffusion pass, Ultimate SD Upscale style:
each tile is refined separately and recomposed with linear feathering over
`--refine-overlap` (so seams are invisible). This both **caps the VRAM peak** (one
tile at a time, independent of the final size) and **enables 4K+**. Try a tile of
1024-1280 (rounded to a multiple of 16) with overlap 64.

```bash
# 4K refine, tiled, seam-free
python app.py --cli -i in.png --factor 4 --denoise 0.30 --steps 12 \
    --refine-tile 1024 --refine-overlap 64 \
    --save-mode local --output-dir out
```

Measured (RTX 5090, base 832x1216 -> x4 = 3328x4864, tile 1024, denoise 0.30):
EXIT in ~86s, VRAM peak ~21.7 / 23.0 GB (vs OOM for whole-image 4K). Combine with
`--cpu-offload` for an even lower peak. Whole-image mode (`--refine-tile 0`) stays
the default and the best choice under ~2048px (no regression).

---

## License

CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial). See `LICENSE.txt`.
