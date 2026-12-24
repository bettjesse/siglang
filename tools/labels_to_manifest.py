"""Draft a signer-video manifest from a sign-dictionary labels file.

Reads a labels.json (a list of {"video", "word", "category", ...}) and writes a manifest in the format
web/public/signs/manifest.json uses, then reports which glosses the eval cases need that it lacks.

    python tools/labels_to_manifest.py labels.json    # clips in web/public/signs/ksl-dictionary/videos/
    python tools/labels_to_manifest.py labels.json --videos DIR --out web/public/signs/manifest.json
    python tools/labels_to_manifest.py labels.json --no-check            # keep entries whose file is missing

Keys: "A lot" -> A-LOT, "Thank You" -> THANK-YOU, "What Are You Doing?" -> WHAT-ARE-YOU-DOING.
Numbered variants ("Come 1", "Come 2"): a plain "Come" wins; otherwise the lowest number becomes COME and
the others COME-2, COME-3, ... The translator only emits the plain gloss, so the default variant is what gets
signed. Pick another default with --prefer COME=2.

The result is a draft: the dictionary's own labels, not checked by a KSL signer. Make sure you are allowed to
use the videos before you share or deploy them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIGNS_DIR = ROOT / "web" / "public" / "signs"
DEFAULT_VIDEOS = SIGNS_DIR / "ksl-dictionary" / "videos"
EVAL_DIR = ROOT / "translator" / "eval"
KEY_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]*$")
VARIANT_RE = re.compile(r"^(.*\S)\s+(\d+)$")
LETTER_CATEGORY = "Alphabet"
NUMBER_WORDS = {
    "ZERO": 0, "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9,
    "TEN": 10, "ELEVEN": 11, "TWELVE": 12, "THIRTEEN": 13, "FOURTEEN": 14, "FIFTEEN": 15, "SIXTEEN": 16,
    "SEVENTEEN": 17, "EIGHTEEN": 18, "NINETEEN": 19, "TWENTY": 20, "THIRTY": 30, "FORTY": 40, "FIFTY": 50,
    "SIXTY": 60, "SEVENTY": 70, "EIGHTY": 80, "NINETY": 90, "ONE-HUNDRED": 100, "ONE-THOUSAND": 1000,
}


def normalize_key(word: str) -> str:
    """Uppercase, apostrophes dropped, every other run of punctuation or spaces becomes one hyphen."""
    word = word.replace("'", "").replace("\u2019", "")
    return re.sub(r"[^A-Z0-9]+", "-", word.upper()).strip("-")


def split_variant(word: str) -> tuple[str, int | None]:
    """'Come 2' -> ('Come', 2); 'Come' -> ('Come', None). A bare number ('30') is not a variant."""
    m = VARIANT_RE.match(word.strip())
    return (m[1], int(m[2])) if m else (word.strip(), None)


def build_manifest(
    entries: list[dict], prefer: dict[str, int] | None = None, exists=lambda _v: True, src=lambda v: v
) -> tuple[dict, dict]:
    """Returns (manifest, report). `exists(video)` says whether the file is present; `src(video)` is the
    path written to the manifest (relative to where the manifest will live)."""
    prefer = prefer or {}
    report: dict = {"missing_files": [], "bad_keys": [], "collisions": [], "variant_defaults": {}}
    letters: dict[str, dict] = {}
    groups: dict[str, dict[int | None, dict]] = defaultdict(dict)

    for e in entries:
        video, word = e.get("video", ""), e.get("word", "")
        if not video or not word:
            continue
        if not exists(video):
            report["missing_files"].append(video)
            continue
        if e.get("category") == LETTER_CATEGORY and re.fullmatch(r"[A-Za-z]", word.strip()):
            letters[word.strip().upper()] = {"src": src(video)}
            continue
        base, number = split_variant(word)
        key = normalize_key(base)
        if not KEY_RE.match(key):
            report["bad_keys"].append(word)
            continue
        if number in groups[key]:
            report["collisions"].append(f"{word} -> {key} (kept {groups[key][number]['video']}, skipped {video})")
            continue
        groups[key][number] = e

    clips: dict[str, dict] = {}
    for key, variants in sorted(groups.items()):
        numbers = sorted(n for n in variants if n is not None)
        if None in variants:
            default = None
        else:
            wanted = prefer.get(key)
            default = wanted if wanted in variants else numbers[0]
        if len(variants) > 1:
            report["variant_defaults"][key] = {
                "default": "plain" if default is None else default,
                "others": [n for n in numbers if n != default],
            }
        for n, e in variants.items():
            name = key if n == default else f"{key}-{n}"
            if name in clips:
                report["collisions"].append(f"{e['word']} -> {name} (already used)")
                continue
            clips[name] = {"src": src(e["video"])}
    # The translator keeps numbers as digits ("30"), the dictionary names them as words ("Thirty").
    for word, value in NUMBER_WORDS.items():
        if word in clips and str(value) not in clips:
            clips[str(value)] = dict(clips[word])
    return {"signer": "KSL dictionary clips (draft, not signer-verified)", "clips": clips, "letters": letters}, report


def eval_glosses(eval_dir: Path = EVAL_DIR) -> dict[str, int]:
    """Gloss -> number of eval signs using it, across the dev and held-out sets."""
    counts: dict[str, int] = defaultdict(int)
    for name in ("cases.json", "holdout.json"):
        path = eval_dir / name
        if not path.exists():
            continue
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
            for token in case["signs"].split():
                counts[token.split("[")[0]] += 1
    return dict(counts)


def coverage(manifest: dict, glosses: dict[str, int]) -> dict:
    """Which eval glosses have a clip, can be fingerspelled, or are missing entirely."""
    clips, letters = manifest["clips"], manifest["letters"]
    covered = sorted(g for g in glosses if g in clips)
    spelled, missing = [], []
    for g in sorted((g for g in glosses if g not in clips), key=lambda g: -glosses[g]):
        (spelled if g.isalpha() and all(ch in letters for ch in g) else missing).append(g)
    return {"covered": covered, "fingerspelled": spelled, "missing": missing}


def parse_prefer(items: list[str]) -> dict[str, int]:
    out = {}
    for item in items:
        key, _, number = item.partition("=")
        if not number.isdigit():
            raise SystemExit(f"--prefer expects GLOSS=NUMBER, got {item!r}")
        out[normalize_key(key)] = int(number)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", type=Path)
    p.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS, help="folder holding the clips (default web/public/signs/ksl-dictionary/videos)")
    p.add_argument("--out", type=Path, default=SIGNS_DIR / "manifest.json", help="default web/public/signs/manifest.json")
    p.add_argument("--no-check", action="store_true", help="include entries even when the video file is not there")
    p.add_argument("--prefer", action="append", default=[], metavar="GLOSS=N", help="default variant for a gloss")
    p.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = p.parse_args()

    entries = json.loads(args.labels.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        print("labels file must be a JSON list", file=sys.stderr)
        return 2
    exists = (lambda _v: True) if args.no_check else (lambda v: (args.videos / v).is_file())
    rel = Path(os.path.relpath(args.videos.resolve(), args.out.resolve().parent))
    if ".." in rel.parts or rel.is_absolute():
        print(f"clips must live inside the manifest's folder ({args.out.parent}); got {args.videos}", file=sys.stderr)
        return 2
    manifest, report = build_manifest(
        entries, parse_prefer(args.prefer), exists, lambda v: (rel / v).as_posix() if rel.parts else v
    )
    cov = coverage(manifest, eval_glosses())

    print(f"{len(entries)} labels -> {len(manifest['clips'])} clips, {len(manifest['letters'])} letters")
    if report["missing_files"]:
        print(f"{len(report['missing_files'])} entries skipped: video not in {args.videos} (use --no-check to keep them)")
    for label in ("bad_keys", "collisions"):
        if report[label]:
            print(f"{label.replace('_', ' ')} ({len(report[label])}): " + "; ".join(report[label][:8]))
    print(f"variants: {len(report['variant_defaults'])} words have several versions; default is the plain or lowest-numbered one")
    total = len(cov["covered"]) + len(cov["fingerspelled"]) + len(cov["missing"])
    print(f"eval glosses: {len(cov['covered'])}/{total} have a clip")
    if cov["fingerspelled"]:
        print("  fingerspelled from letters: " + ", ".join(cov["fingerspelled"]))
    if cov["missing"]:
        print("  MISSING (no clip, cannot be spelled): " + ", ".join(cov["missing"]))

    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
