"""Sign vocabulary: glosses the avatar lexicon has, avatar signs captured from videos, and glosses with a signer video clip."""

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
    return os.environ.get("SIGNER_VIDEO_ONLY", "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_vocabulary(
    lexicon: Path | None = None,
    manifest: Path | None = None,
    video_only: bool | None = None,
    captured: Path | None = None,
) -> tuple[list[str], bool]:
    """Returns (vocabulary, strict). Strict means only glosses with a signer video are offered, so the
    translator should rephrase into them rather than spell. Without a usable manifest it falls back to everything."""
    lexicon = lexicon or Path(os.environ.get("LEXICON_PATH") or DEFAULT_LEXICON)
    manifest = manifest or Path(os.environ.get("VIDEO_MANIFEST_PATH") or DEFAULT_MANIFEST)
    captured = captured or Path(os.environ.get("AVATAR_SIGNS_PATH") or DEFAULT_CAPTURED)
    video = _manifest_glosses(manifest)
    if video_only is None:
        video_only = video_only_requested()
    if video_only:
        if video:
            return sorted(video), True
        log.warning("SIGNER_VIDEO_ONLY is set but no signer-video glosses were found at %s; using the full vocabulary", manifest)
    return sorted(_lexicon_glosses(lexicon) | _captured_glosses(captured) | video), False


def load_vocabulary(
    lexicon: Path | None = None, manifest: Path | None = None, video_only: bool | None = None, captured: Path | None = None
) -> list[str]:
    return resolve_vocabulary(lexicon, manifest, video_only, captured)[0]

