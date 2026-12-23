# Signer video clips

Drop recorded KSL signer clips here to use **Signer videos** mode in the UI. Every sign shown comes
from a real recording, so it is only as correct as the signer and the recording.

Files in this folder, other than this README and `manifest.example.json`, are git-ignored until the team
decides where videos live (Git LFS or object storage: they are too big for a normal repo).

## Manifest

`manifest.json` maps glosses to clips. `src` is relative to this folder.

```json
{
  "signer": "Name or credit of the signer",
  "clips": {
    "HELLO":     { "src": "hello.mp4", "start": 0.2, "end": 1.4 },
    "THANK-YOU": { "src": "thank-you.mp4" }
  },
  "letters": {
    "A": { "src": "letters/a.mp4" }
  }
}
```

- `start` / `end` (seconds) trim the clip; both are optional.
- `rests` (optional, used only by `tools/extract_avatar_signs.py`): `"right on left"` or `"left on right"` for a
  sign where one hand rests on the other's upturned palm, e.g. KSL HELP (a fist on a palm, lifted). The camera
  can't see which hand is on top, so the avatar needs to be told. Use the signer's real right and left.
- `"mirrored": true` at the top level (next to `"signer"`) says the clips are mirror images, as phone selfie
  cameras often save them (text on clothing reads backwards). `tools/extract_avatar_signs.py` then flips them,
  so the avatar signs with the same hand as the signer really did.
- `repeats` (optional, used only by `tools/extract_avatar_signs.py`; on a clip, or at the top level for all
  clips): how many times the sign is performed in the clip, default 2. The avatar keeps one performance. The signer should pause in the sign's end pose between
  performances; that pause is how they are told apart.
- `letters` are optional. If every letter of an unknown word has a clip, the word is fingerspelled;
  otherwise the UI shows a text card for it.
- Keys are uppercase glosses and must match what the translator emits (see `translator/app/prompt.py`).
  The translator's vocabulary includes every gloss listed here, so it will use them.
- `src` must be a plain relative path (no `..`, no `https://`, no leading `/`).

## Recording tips

Same framing, lighting, background and clothing for every clip. Hands and face fully visible.
Start and end with hands at rest so clips cut together cleanly, and use `start` / `end` to trim.
Hold the sign's first position for a moment before moving: the avatar's version of the sign starts from that hold.
Use MP4 (H.264) or WebM, 720p, no audio needed.

## Teaching the 3D avatar

The avatar only uses these clips after you run `tools/extract_avatar_signs.py`, which turns them into
`web/public/avatar-signs.json`. See "Teaching the 3D avatar from signer videos" in the main README. Tracking
works best with good light, a plain background, the camera about 2 m away at chest height, and both hands
staying inside the frame the whole time.

## Placeholder clips for testing

`python tools/make_demo_clips.py` writes clearly-labelled **placeholder** clips (coloured cards with the
word on them, not signs) and a `manifest.json`, for testing the player. Needs `ffmpeg`.
