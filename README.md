# StoryFrame Studio – Group 7 (CSC10014 Computational Thinking, 2026)

## Run
    pip install -r requirements.txt             # use a virtual environment; do not commit env/
    python -m pytest -q                         # unit + regression tests
    python -m evaluation.budget_benchmark       # -> outputs/budget_benchmark.csv
    python -m evaluation.router_benchmark       # -> outputs/router_benchmark.csv
    python -m evaluation.voice_benchmark        # -> outputs/voice_benchmark.csv (simulated TTS)
    python -m evaluation.scene_benchmark        # -> outputs/scene_benchmark.csv
    python -m modules.pipeline.cli "Make a 90-second infographic video about sleep" --topic sleep
    python -m modules.pipeline.cli "Tạo video infographic 90 giây về giấc ngủ" --topic sleep_vi --voice vi-hoaimy
    python -m modules.voice_library.cli [--language vi] [--check]   # list voices / verify them on the TTS engine
    python -m evaluation.visual_engine_benchmark     # -> outputs/visual_engine_benchmark.csv (Topic-aware Visual Engine)
    python -m evaluation.cache_benchmark [--sweep]   # -> outputs/cache_benchmark.csv (Output Cache / Reuse Manager)
    python -m streamlit run app.py              # StoryFrame Studio workspace (new UI, see "The workspace" below)
    python -m evaluation.measure_tts --make-manifest   # real TTS measurement workflow, see docs/team-brief-next-steps.md
    python -m modules.video.make_video "Make a 90-second infographic video about sleep" --pack sleep   # -> MP4 + SRT + report
    python -m evaluation.animation_benchmark         # ANIMATION motion quality (offline)
    python -m evaluation.video_benchmark             # duration-adjustment loop

## The workspace (`python -m streamlit run app.py`)
Requires Python 3.10+. Run these from the project root folder (so `.streamlit/config.toml`, the dark theme, is picked up):

    python -m venv .venv                                    # optional but recommended
    .venv\Scripts\activate                                  # Windows PowerShell  (macOS/Linux: source .venv/bin/activate)
    python -m pip install -r requirements.txt -r requirements-video.txt
    python -m streamlit run app.py

`requirements-video.txt` adds Pillow, numpy and `imageio-ffmpeg` (a bundled FFmpeg), which the video maker needs
(`requirements.txt` now lists them too, together with `edge-tts` and `gTTS`).
Optional voices: `python -m pip install pyttsx3` (offline system voice) or `edge-tts` (online, sends the narration text to Microsoft).

Always use the `python -m pip ...` / `python -m streamlit ...` form. With several Pythons installed (common on Windows),
a bare `pip` or `streamlit` can belong to a different Python than `python`, and packages then look "missing".

### Troubleshooting
| Message in the app | Cause and fix |
|---|---|
| **FFmpeg was not found** | FFmpeg is neither on PATH nor installed through `imageio-ffmpeg` *for the Python that runs Streamlit*. Run `python -m pip install imageio-ffmpeg`, check with `python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`, then restart Streamlit (Ctrl+C, run again). Alternative: `winget install Gyan.FFmpeg`, then open a new terminal. |
| `ModuleNotFoundError` for a package you just installed | `pip` and `python` point to different Pythons. Compare `python -c "import sys; print(sys.executable)"` with the path shown by `pip --version`; install with `python -m pip install ...`. |
| Buttons or inputs look white / the theme is light | Streamlit was started outside the project folder, so `.streamlit/config.toml` was not read. `cd` into the project root and restart. |
| **Create Video** is greyed out | Read the red/amber messages above the button; each one names what to fix (empty topic, missing reference text, voice language mismatch, budget too low, FFmpeg). |
| Video has no sound | The *Silent* voice engine is selected (the default when `pyttsx3` is not installed). Install `pyttsx3` or choose the Edge voice in the Voice tab. |
| A topic like "Explain AI" has no material | Press **Research** on step 1 (REASON step, `modules/reason`; free Gemini / Groq key or Pollinations, needs internet and your consent), then review the text. Or use a demo template, or paste / upload your own reference text (full sentences of 8-24 words). |

New in the workspace:
- New Project has four steps (question, format, voice, budget); the **Research** button is on step 1.
- The voice can be matched to the topic automatically; the budget can be automatic or your own limit (tight or excess budgets must be confirmed).
- Video quality: 480p / 720p / 1080p. Duration follows your question (60-120 s), otherwise the narration.
- Video Studio can edit scenes, voice and subtitles and render a new video (the original is kept).
- Light / dark theme switch in the sidebar.

Flow: **New Project → enter topic → configure video → see the cost estimate → Create Video → review the storyboard and timeline → download**.

| Screen | What it does |
|---|---|
| New Project | Prompt composer (topic, optional reference text or `.txt`/`.md` upload, instructions), format cards, duration / budget / language / voice / speed / subtitles, live cost estimate from the Budget Optimizer |
| Generation | Seven-stage tracker; a stage turns green only when the backend log confirms it; live render progress |
| Video Studio | Real MP4 player, timeline (video / audio / subtitles), storyboard (cards or table), read-only properties, quality checks, downloads (MP4, SRT, report JSON) |
| My Projects / Recent | The videos found in `outputs/videos/` |
| Templates | The demo claim packs (sleep, inflation; English and Vietnamese) as one-click starts |
| Voice Library | Voices from `data/voice_library.json`; preview only when `edge-tts` or bundled samples exist |
| Settings | Environment status, links to the original pages (Pipeline lab, Classic video maker), list of what is not built |

Code layout: `app.py` routes; `ui/theme.py` design tokens + CSS; `ui/components.py` reusable HTML components; `ui/adapters.py`
pure reshaping of backend results; `ui/runner.py` the only place that calls the backend; `ui/views/` one module per screen.
`.streamlit/config.toml` sets the dark theme. Tests: `tests/test_ui_layer.py`. Details and the list of simulated / unavailable
features: `docs/ui-redesign.md`.

## Deploy (Streamlit Community Cloud)
Main file `app.py`; system packages come from `packages.txt`. Paste the keys from `.streamlit/secrets.toml.example` into the
app's **Secrets** box (`STORYFRAME_DEFAULT_ENGINE = "edge"` sets the server voice). **Never commit real keys: the repo is public.**
Step by step: `docs/DEPLOY.md`.

## Status
| Module | State |
|---|---|
| core/models, core/config | done |
| modules/budget_optimizer | v0, v1, v2 + tests + benchmark (docs/iteration-log.md) |
| modules/router | v0, v1, v2 + 46 labeled cases (docs/iteration-log-router.md) |
| modules/voice_segmenter | F1-F4 + post-TTS repair + tests + benchmark on simulated TTS (docs/iteration-log-voice.md) |
| modules/scene_segmenter | D1 greedy, D2 MMR, D2f MMR + facet, scenes/layouts (docs/iteration-log-scene.md) |
| timeline_assembler | v0: S12/S13 checks (pure function) |
| modules/voice_library + providers/edge_tts_provider | 8 EN/VI voices, speaking-speed choice, language check, optional preview (docs/voice-library.md); speaking rates still ASSUMED |
| modules/pipeline + pages/2_Pipeline_lab.py | Lab04 feature: Router → Scene → Budget → Voice → Timeline, CLI + Streamlit lab page (specs/001-pipeline-demo/) |
| ui/ + app.py | "Dark Premium AI Studio" workspace: prompt composer, configuration panel, generation progress, Video Studio (docs/ui-redesign.md) |
| modules/visual_engine | Topic-aware Visual Engine for ANIMATION: topic analysis, per-domain kits, content-aware motion, word-level sync, quality checks (docs/topic-aware-visual-engine.md) |
| modules/reason | REASON v1: a free online LLM writes reference text from a bare question; format/language/no-number checks, user review (docs/reason-step.md). Partial fact check against Wikipedia; still review the text |
| modules/output_cache | Output Cache / Reuse Manager: the same question in another format reuses the stored AI claims (and REASON text); v0-v3 matching + 43 labelled cases + guards (docs/output-cache.md, docs/iteration-log-cache.md). Token savings NOT measured; labels not yet reviewed by the team |
| modules/budget_validation | input check and user confirmation of the budget |
| modules/video | jointed stick figure, camera moves, scene transitions, optional motion capture |
| modules/voice_library/casting | picks voice, speed and pitch from the topic |
| narration script generator, real providers, verified REASON (sources) | TODO |

## AI integration (free, optional) – INFOGRAPHIC
An AI **reads your input** (topic and/or reference text), chooses the claims, and describes one picture that shows exactly each claim.
An image model draws that picture; the claim is still drawn **by code** next to it, so every word on screen comes from the claim (S15).
Any failure falls back, scene by scene, to the drawn infographic. Code: `modules/ai/` (tests: `tests/test_ai.py`, no network needed).

    # 1) AI reads the input + free AI picture per scene (online: needs --allow-online; Pollinations needs no key)
    python -m modules.video.make_video "Make a 90-second infographic video about sleep" --reference notes.txt \
        --ai-read pollinations --ai-image pollinations --allow-online
    # 2) topic only (no reference text): the AI writes the claims; they are NOT verified and contain no digits
    python -m modules.video.make_video "Make a 90-second infographic video about why we sleep" --ai-read pollinations --ai-image pollinations --allow-online
    # 3) pictures made by hand in Google Flow / ImageFX / Gemini app (free): export prompts, save <claim_id>.png, render
    python -m modules.video.make_video "..." --reference notes.txt --ai-read gemini --ai-image folder --ai-folder kit --export-kit
    python -m modules.video.make_video "..." --reference notes.txt --ai-read gemini --ai-image folder --ai-folder kit

| Option | Cost / key | Notes |
|---|---|---|
| `--ai-read pollinations` | free, no key | anonymous tier, rate limited; your text is sent to Pollinations |
| `--ai-read gemini` | free key from Google AI Studio in `GEMINI_API_KEY` (`GEMINI_TEXT_MODEL` to change model) | free tier may use prompts to improve Google products |
| `--ai-image pollinations` | free, no key | anonymous tier: about one picture per 45 s (12 scenes ~ 9 min); pictures are cached in `outputs/ai_cache/` |
| `--ai-image folder` | free (hand-made) | Google Flow / ImageFX / Gemini app have no free API; `--export-kit` writes `prompts.md` |

Checks: with reference text a claim is kept only if >= 85 % of its words are in your text; topic-only claims are checked against one Wikipedia article
(contradicted sentences and unconfirmed numbers are dropped; other unconfirmed statements can remain). UI: *More options -> AI (free)*. 

### New AI options
    # ANIMATION with AI-chosen gestures
    python -m modules.video.make_video "Make a 90-second animation video about why we sleep" --ai-read auto --ai-director auto --allow-online

| Option | Cost / key | Notes |
|---|---|---|
| `--ai-read auto` | optional keys | Gemini, then Groq (`GROQ_API_KEY`), then Pollinations |
| `--ai-image cloudflare` | free daily quota; `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | 10,000 neurons per day |
| `--ai-director auto` | same keys as `--ai-read auto` | ANIMATION: storyboard (objects, gestures, faces) and AI critic when the model supports them |
| `--mocap folder` / `local` | no key | with `--ai-director`; needs `--mocap-path` |

In the UI, AI for ANIMATION is automatic (reads the input, directs the figure, draws the background).

Record this in `docs/team-contributions.md` ("Record of AI tool use") and verify the pictures before submitting.

## For team members
Read `docs/team-brief-next-steps.md`; if you use an AI assistant, start from `docs/ai-assistant-prompt.md`.