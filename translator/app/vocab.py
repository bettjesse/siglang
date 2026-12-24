"""Sign vocabulary: glosses the avatar can sign (hand-authored lexicon and signs captured from videos), plus, for
Signer videos mode only, glosses with a video clip."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEXICON = ROOT / "web" / "src" / "lexicon.ts"
DEFAULT_MANIFEST = ROOT / "web" / "public" / "signs" / "manifest.json"
DEFAULT_CAPTURED = ROOT / "web" / "public" / "avatar-signs.json"
DEFAULT_CAPTURED_LOCAL = ROOT / "web" / "public" / "signs" / "avatar-signs.local.json"
_GLOSS_RE = re.compile(r'gloss:\s*"([A-Z0-9-]+)"')


def _lexicon_glosses(path: Path) -> set[str]:
    try:
        return set(_GLOSS_RE.findall(path.read_text(encoding="utf-8")))
    except OSError as e:
        log.warning("cannot read sign lexicon %s (%s)", path, e)
        return set()


def _manifest_glosses(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        clips = json.loads(path.read_text(encoding="utf-8")).get("clips", {})
        return {k.strip().upper() for k in clips} if isinstance(clips, dict) else set()
    except (OSError, ValueError, AttributeError) as e:
        log.warning("cannot read signer-video manifest %s (%s)", path, e)
        return set()


def _captured_glosses(path: Path) -> set[str]:
    """Avatar signs made from signer videos by tools/extract_avatar_signs.py."""
    if not path.exists():
        return set()
    try:
        signs = json.loads(path.read_text(encoding="utf-8")).get("signs", [])
        return {s["gloss"].strip().upper() for s in signs if isinstance(s, dict) and isinstance(s.get("gloss"), str)}
    except (OSError, ValueError, AttributeError, TypeError) as e:
        log.warning("cannot read captured avatar signs %s (%s)", path, e)
        return set()


def video_only_requested() -> bool:
    return _flag("SIGNER_VIDEO_ONLY")


def include_video_vocab_requested() -> bool:
    return _flag("INCLUDE_VIDEO_VOCAB")


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_vocabulary(
    lexicon: Path | None = None,
    manifest: Path | None = None,
    video_only: bool | None = None,
    captured: Path | None = None,
    include_video: bool | None = None,
) -> tuple[list[str], bool]:
    """Returns (vocabulary, strict).

    By default the translator is only offered glosses the avatar can sign: the hand-authored lexicon plus signs
    captured from video (avatar-signs.json and the git-ignored avatar-signs.local.json). The manifest is the
    extractor's input list and can hold thousands of clips, so its glosses are added only for Signer videos mode
    (INCLUDE_VIDEO_VOCAB=1). Strict (SIGNER_VIDEO_ONLY=1) offers only glosses with a video clip, so the translator
    should rephrase into them rather than spell; without a usable manifest it falls back to the default set."""
    lexicon = lexicon or Path(os.environ.get("LEXICON_PATH") or DEFAULT_LEXICON)
    manifest = manifest or Path(os.environ.get("VIDEO_MANIFEST_PATH") or DEFAULT_MANIFEST)
    captured_files = [captured] if captured else [
        Path(os.environ.get("AVATAR_SIGNS_PATH") or DEFAULT_CAPTURED),
        Path(os.environ.get("AVATAR_SIGNS_LOCAL_PATH") or DEFAULT_CAPTURED_LOCAL),
    ]
    video = _manifest_glosses(manifest)
    if video_only is None:
        video_only = video_only_requested()
    if include_video is None:
        include_video = include_video_vocab_requested()
    if video_only:
        if video:
            return sorted(video), True
        log.warning("SIGNER_VIDEO_ONLY is set but no signer-video glosses were found at %s; using the default vocabulary", manifest)
    avatar = _lexicon_glosses(lexicon).union(*(_captured_glosses(p) for p in captured_files))
    return sorted(avatar | video if include_video else avatar), False


def load_vocabulary(
    lexicon: Path | None = None,
    manifest: Path | None = None,
    video_only: bool | None = None,
    captured: Path | None = None,
    include_video: bool | None = None,
) -> list[str]:
    return resolve_vocabulary(lexicon, manifest, video_only, captured, include_video)[0]

