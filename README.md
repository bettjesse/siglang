# SigLang — Voice → Kenyan Sign Language (KSL) 3D avatar

Speak (or type) English; a 3D avatar signs it in KSL.

- **Microphone toggle** (click, or press **M**) — on: keep talking; each phrase is translated as you speak and appended
  to the signing (Chrome/Edge speech recognition). The avatar speeds up slightly if it falls behind. In browsers without
  speech recognition, mic on records and mic off sends the clip to Azure Whisper, then signs it.
- **Type** — sign typed text.

```
Mic ──► speech-to-text ──► English text ──► KSL gloss ──► sign clips ──► Three.js avatar
        (Azure Whisper or     (Go server)    (Python service  (web/src/      (web/src/avatar.ts)
         browser speech)                      → Azure OpenAI)  lexicon.ts)
```

> ⚠️ Prototype. The sign animations are rough hand-authored placeholders, **not verified KSL**.

## Run

```bash
# 1. translator service (Python 3.11+) — English → KSL gloss + facial markers
cd translator
python -m venv .venv && .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:create_app --factory --port 8000

# 2. backend (Go 1.22+)
cd server
cp .env.example .env   # fill in your Azure OpenAI values, keep TRANSLATOR_URL=http://127.0.0.1:8000
go run .               # http://localhost:8080

# 3. frontend (Node 22+)
cd web
npm install
npm run dev -- --port 5180   # http://localhost:5180 (proxies /api to :8080)
```

Production: `cd web && npm run build`, then `go run .` in `server/` serves `web/dist` on :8080.

Tests: `cd server && go test ./...` · `cd translator && python -m pytest` · `cd web && npm test` · Typecheck: `cd web && npm run typecheck`

## Signer videos mode (real signs)

The UI has a **Signer** switch: *3D avatar* (animated from hand-authored sign data, not verified KSL) or *Signer videos*, which plays
recorded clips of a real signer back to back, one per gloss. Every sign is exactly what was recorded.
Put clips and a `manifest.json` in `web/public/signs/` (format and recording tips in
[`web/public/signs/README.md`](web/public/signs/README.md)). The mode is disabled until a manifest exists.
Unknown words are fingerspelled from letter clips if provided, otherwise shown as a text card.
The translator's vocabulary includes every gloss in the manifest. Set `SIGNER_VIDEO_ONLY=1` to offer the model
only glosses that have a clip (and tell it to rephrase into them), so less gets fingerspelled; names and numbers
still are. It falls back to the full vocabulary if no manifest exists, and the eval honours the same setting, so
compare against baselines only with it off. To try the player before real footage
exists, `python tools/make_demo_clips.py` generates labelled placeholder clips (needs `ffmpeg`).

Translation eval (calls Azure, needs the same `.env`): `cd translator && python -m eval.run`. It scores `eval/cases.json` against the live prompt/model and compares with `eval/baseline.json`; `--cases eval/holdout.json` runs the held-out set. Use `--tag question` for a subset, `--fail-under 0.9` to gate on `exact_full`, and `--update-baseline` to accept a run. The expected answers are not signer-verified.

**Signer review.** `python -m eval.review export` writes `eval/review-cases.csv` (`--cases eval/holdout.json` for the held-out set, `--only-unreviewed` to skip finished cases). A signer opens it in Excel or Google Sheets and, per row, either types the right sequence into `corrected_signs` (same notation as `current_signs`, e.g. `YOU[brow-down] NAME[brow-down] WHAT[brow-down]`; `(none)` for nothing) or writes `yes` in `reviewed` to confirm the current one. `python -m eval.review import <sheet.csv> [--dry-run]` validates every row, then updates the case file and sets `"reviewed": true`; if any row is invalid nothing is written. `python -m eval.run --reviewed-only` then scores only confirmed cases (it refuses `--update-baseline` in that mode), and every run prints how many selected cases are reviewed. Keep the sheet's `id`/`text` columns untouched.

## Configuration (`server/.env`, never commit it)

The Python service reads the same `server/.env` (a `translator/.env` takes precedence if present).

| Variable | Purpose |
|---|---|
| `AZURE_OPENAI_ENDPOINT` | e.g. `https://<resource>.openai.azure.com` |
| `AZURE_OPENAI_API_KEY` | resource key |
| `AZURE_OPENAI_API_VERSION` | e.g. `2024-12-01-preview` |
| `AZURE_OPENAI_DEPLOYMENT` | chat model for English → KSL gloss (e.g. `gpt-4.1-mini`), used by the Python service |
| `AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT` | speech model (`whisper`, `gpt-4o-mini-transcribe`). Empty = browser speech recognition (Chrome/Edge) |
| `TRANSCRIBE_LANGUAGE` | optional ISO code, e.g. `en` or `sw` |
| `TRANSLATOR_URL` | Python translator, e.g. `http://127.0.0.1:8000`. Empty = word-rule translator only |
| `LEXICON_PATH` | optional; sign lexicon the Python service reads its vocabulary from (default `web/src/lexicon.ts`) |
| `SIGNER_VIDEO_ONLY` | optional; `1` limits the translator's vocabulary to glosses with a signer video clip (see Signer videos mode) |
| `SITE_PASSWORD` | optional; puts the whole site behind a browser password prompt (any username). `/api/health` stays open for hosting health checks. Use it for shared staging links so others can't spend your Azure credits |

If `TRANSLATOR_URL` is empty, or the service is down or errors, the Go server uses the word-rule translator in `server/translate.go`.

## Code map

| File | Role |
|---|---|
| `server/main.go` | HTTP API: `GET /api/health`, `POST /api/transcribe` (multipart `audio`), `POST /api/translate` (`{"text"}`) → `{"text","gloss":[...],"signs":[{"gloss","nmm"?}]}` |
| `server/remote.go` | Client for the Python translator service, with rule fallback |
| `server/gloss.go` | `Sign` type, allowed non-manual markers, gloss normalisation |
| `server/transcribe.go` | Azure OpenAI audio transcription client (`Transcriber` interface) |
| `server/translate.go` | `Translator` interface + word-rule fallback |
| `translator/app/main.py` | FastAPI: `POST /translate` (`{"text"}`) → `{"signs":[{"gloss","nmm"?}]}`, `GET /health` |
| `translator/app/prompt.py` | KSL gloss system prompt and few-shot examples. The model returns clauses (`statement`, `wh-question`, `yn-question`) with glosses; it does not place markers |
| `translator/app/gloss.py`, `vocab.py` | Derives non-manual markers (`brow-down`, `brow-up`, `head-shake`, `head-nod`) from clause kinds, gloss aliases (`HOUSE`→`HOME`); vocabulary parsed from `web/src/lexicon.ts` |
| `translator/app/llm.py` | Azure OpenAI chat client, settings, error wrapping |
| `translator/eval/` | Eval harness: `cases.json` (dev set), `holdout.json` (held-out, don't tune against it), `metrics.py`, `run.py`, `review.py` (signer review sheet export/import), `baseline*.json` |
| `web/src/types.ts` | **Sign data format** (`SignClip`, `Keyframe`, `HandPose`, `Handshape`) |
| `web/src/handshapes.ts` | Handshape library (finger curls, thumb, spread) |
| `web/src/lexicon.ts` | Sign clips per gloss + fingerspelling; `registerSigns()` to load more |
| `web/src/timeline.ts` | Gloss → clip sequence → interpolated timeline (unknown glosses are fingerspelled) |
| `web/src/vrmAvatar.ts` | Loads `web/public/avatar.vrm` (VRM 1.0, e.g. from VRoid Studio) and drives its arms (IK), fingers, head and facial expressions from the sign data; facial markers map to `angry`/`surprised` expressions and head nods/shakes |
| `web/src/avatar.ts` | Procedural fallback avatar used when no VRM is present; also exports the two-bone IK solver |
| `web/public/avatar.vrm` | The signer avatar (made in VRoid Studio). Replace it to change the character; keep full finger bones |
| `web/src/signvideo.ts` | Signer-video manifest parsing and gloss → clip planning (pure, unit tested in `web/test/`) |
| `web/src/videoplayer.ts` | Plays planned clips back to back with two alternating `<video>` elements; supports appending for live mode |
| `web/src/clipcache.ts` | Downloads clips ahead of time (the whole manifest when Signer videos is selected, and each plan as it arrives) and serves them as blob URLs, so the first clip starts without a network wait; unit tested |
| `web/public/signs/` | Signer clips + `manifest.json` (git-ignored; see its README and `manifest.example.json`) |
| `tools/make_demo_clips.py` | Generates labelled placeholder clips for testing the player |
| `web/src/main.ts` | UI, recording, playback |

## Handoff for the AI engineer (phase 2)

The pipeline runs end to end. The two pluggable parts to improve are:

1. **Translation quality** — `translator/app/prompt.py` (Python service). Improve the prompt with a KSL linguist,
   add few-shot examples, non-manual markers (facial grammar, e.g. `{"gloss":"WHAT","nmm":"brow-down"}`),
   or a fine-tuned model. Keep the output limited to glosses that exist in the sign library (or fingerspell).
2. **Real sign data** — fastest path to correct signs is **Signer videos mode** (see above): record Deaf KSL
   signers and fill `web/public/signs/`. To replace the avatar placeholders in `web/src/lexicon.ts` instead,
   suggested route: record/collect KSL signer
   videos → MediaPipe Holistic/Hands landmarks → convert to `SignClip` JSON (wrist `pos`, hand `rot`,
   per-finger curls) → load via `registerSigns()`. Longer term: retarget to a rigged humanoid (GLB/VRM) with
   face blendshapes instead of the procedural avatar.
3. **Quality** — coarticulation between signs, facial expressions, streaming (sign while the user is still talking).
4. **Validation with the Deaf KSL community** before any real use.

Coordinate conventions for sign data are documented at the top of `web/src/types.ts`.
