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
By default the translator's vocabulary is only what the avatar can sign (the hand-authored lexicon plus signs
extracted from videos, including `avatar-signs.local.json`), because a manifest can hold thousands of clips and
a prompt that long is slow, hits Azure token limits and lets the model pick words the avatar cannot sign. For
Signer videos mode set `INCLUDE_VIDEO_VOCAB=1` to add every manifest gloss, or `SIGNER_VIDEO_ONLY=1` to offer only
glosses that have a clip (and tell the model to rephrase into them), so less gets fingerspelled; names and
numbers still are. The strict mode falls back to the default vocabulary if no manifest exists, and the eval
honours the same settings, so compare against baselines only with both off. To try the player before real footage
exists, `python tools/make_demo_clips.py` generates labelled placeholder clips (needs `ffmpeg`).

## Teaching the 3D avatar from signer videos

The avatar does **not** learn from the videos by itself: run the extractor after adding or replacing clips.
It tracks the signer's body and hands in every clip in `web/public/signs/manifest.json` with MediaPipe and
writes `web/public/avatar-signs.json` (hand positions, hand rotations, finger curls). The web app loads that
file at startup and uses those signs instead of the hand-authored ones; the translator adds their glosses to
its vocabulary (restart it).

```bash
# once: Python 3.9–3.12 (MediaPipe has no wheels for newer versions yet)
python3.12 -m venv tools/.venv && tools/.venv/bin/pip install -r tools/requirements.txt
tools/.venv/bin/python tools/extract_avatar_signs.py              # every clip in the manifest
tools/.venv/bin/python tools/extract_avatar_signs.py --gloss WELCOME   # just one (others are kept)
```

The first run downloads the MediaPipe models to `tools/models/`.

**Mirrored videos.** Phone selfie cameras often save a mirror image (text on clothing reads backwards). The
signer's right hand is then on the right of the picture and the avatar would sign with its left. Put
`"mirrored": true` at the top of the manifest (or pass `--mirror`) and the clips are flipped before tracking.

How a clip becomes a sign:

- **Where the hands are** is measured in the picture, relative to the signer's body: against the shoulders
  beside the body, and against the head (chin, eyes, ears) from the chin up, so a hand at the chin or beside
  the head lands there on the avatar whatever its proportions. Positions are of the middle knuckle
  (`"at": "knuckle"` in the sign data), not the wrist, so the hand itself lands where the signer's hand was
  whatever the avatar's hand size.
- **Which way the hand faces and its finger shape** come from MediaPipe's 3D hand, but only in frames where it
  is believable. When a hand is edge-on to the camera or the hands overlap, the 3D hand collapses or mixes the
  two hands up; those frames take the hand's direction from the picture and borrow the palm's roll and the
  finger shape from reliable frames nearby. How far the hand tips toward or away from the camera is the
  tracker's weakest guess, so only part of it is used. The extractor prints, per hand, the share of frames that
  were reliable: a low figure means that hand's shape and roll are partly guesses, so check it against the video.
- **Fingers going loose.** Signers relax their fingers as they finish a sign. Copied onto the avatar that reads
  as a new handshape, so if a hand ends with only a slight change from the last handshape it held steady, the
  extractor keeps that handshape to the end and says so ("fingers going loose at the end ignored"). A clear
  change, such as closing into a fist, is kept. If a sign really does end with a small finger change, check it.
  Likewise the avatar's thumb is held clear of curled fingers unless the signer's thumb and index tips touch.
- **Repeats.** Our signer performs every sign **twice** so it's easy to follow, pausing in the sign's end pose
  in between. The extractor finds that recurring end pose (timing doesn't matter) and keeps one performance: the
  first, unless a later one was tracked clearly better. `--repeats N` changes the count for every clip,
  `"repeats": 1` on a manifest entry for one clip. If it can't tell the performances apart it keeps the whole
  clip and says so; trim such a clip with `start`/`end` in the manifest.
- **Hands that touch.** While the hands overlap in the picture they are given the same distance from the
  camera, and a hand's 3D reading is believed only if it holds steady (a tracker mixing the two hands up jumps
  about). One camera still can't tell which hand is on top or that a palm faces up, so a sign where one hand
  rests on the other's palm needs a hint on its manifest entry: `"rests": "right on left"` (the signer's real
  right and left). While the hands overlap, the bottom hand is then laid palm up and the top hand stood on it;
  where the hands are, how high and when still come from the video.
- **Signs performed once** (`"repeats": 1`, on a clip or at the top of the manifest). If the clip ends with
  the hands back where they started, the sign stops where they set off back there, keeping at most 0.6 s of a
  final held pose.
- **Resting hands.** A hand that stays where it rested, or hangs below that, for nearly the whole sign is left
  out (the avatar keeps that hand at its side), and the extractor says so. Check two-handed signs done low.
- **Start and end.** Clips must open with the signer at rest. The sign starts at the first pose a hand holds
  (for HELLO, hands at the temples), or, if it holds none before the end, once a hand is well away from where
  it rested. The signer's rest pose and the move out of it are dropped: the avatar gets to the first pose from
  its own rest pose, taking longer the further the hands have to go. It ends shortly after the last pose is reached.

**Trying signs out locally.** `--manifest` and `--out` point the extractor at another set of clips. The app also
loads `web/public/signs/avatar-signs.local.json` if it exists, on top of `avatar-signs.json`; that folder is
git-ignored, so signs made from footage you have no right to redistribute stay on your machine. Delete the file to
go back.

Results are approximate, fingers especially. They get worse in dim light, when a hand leaves the frame, and when
the signer stands close to the camera (hands held forward then look bigger and further out than they are):
record from about 2 m. Compare each sign with its video and have a KSL signer confirm it. Delete a sign from
`avatar-signs.json` to fall back to the hand-authored one.
Tests: `cd tools && .venv/bin/python -m pytest`.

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
| `AVATAR_SIGNS_PATH` | optional; avatar signs extracted from signer videos, added to the vocabulary (default `web/public/avatar-signs.json`); `AVATAR_SIGNS_LOCAL_PATH` does the same for the git-ignored `web/public/signs/avatar-signs.local.json` |
| `INCLUDE_VIDEO_VOCAB` | optional; `1` also adds every `manifest.json` gloss to the vocabulary (for Signer videos mode; off by default so a big manifest does not bloat the prompt) |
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
| `tools/labels_to_manifest.py` | Drafts `manifest.json` from a dictionary `labels.json` (keys like `A-LOT`, default among numbered variants, digit aliases for number words) and reports which eval-case glosses still have no clip; unit tested in `tools/tests/` |
| `tools/extract_avatar_signs.py`, `avatar_pose.py` | Signer videos → avatar signs (`web/public/avatar-signs.json`) with MediaPipe; the landmark → sign-data maths is in `avatar_pose.py` (unit tested in `tools/tests/`) |
| `web/src/capturedsigns.ts` | Validates `avatar-signs.json`; `main.ts` registers its signs with `registerSigns()` |
| `web/src/livechunk.ts` | Decides how many words of a phrase still being spoken can be translated now, without cutting a multi-word sign ("thank you") in half; unit tested |
| `web/src/main.ts` | UI, recording, playback |

## Handoff for the AI engineer (phase 2)

The pipeline runs end to end. The two pluggable parts to improve are:

1. **Translation quality** — `translator/app/prompt.py` (Python service). Improve the prompt with a KSL linguist,
   add few-shot examples, non-manual markers (facial grammar, e.g. `{"gloss":"WHAT","nmm":"brow-down"}`),
   or a fine-tuned model. Keep the output limited to glosses that exist in the sign library (or fingerspell).
2. **Real sign data** — fastest path to correct signs is **Signer videos mode** (see above): record Deaf KSL
   signers and fill    `web/public/signs/`. The same clips can drive the avatar: `tools/extract_avatar_signs.py` (see "Teaching the
   3D avatar from signer videos") runs MediaPipe pose + hand tracking and writes `SignClip` JSON (wrist `pos`,
   hand `rot`, per-finger curls) that the web app loads via `registerSigns()`. Next steps there: better
   finger/thumb fitting, contact points (hand-to-face/body), and smoothing tuned per sign. Longer term: retarget to a rigged humanoid (GLB/VRM) with
   face blendshapes instead of the procedural avatar.
3. **Quality** — coarticulation between signs, facial expressions, streaming (sign while the user is still talking).
4. **Validation with the Deaf KSL community** before any real use.

Coordinate conventions for sign data are documented at the top of `web/src/types.ts`.
