import json

import pytest

from labels_to_manifest import build_manifest, coverage, eval_glosses, main, normalize_key, parse_prefer, split_variant


def entry(word, video=None, category="General"):
    return {"word": word, "video": video or word.lower().replace(" ", "_") + ".mp4", "category": category}


@pytest.mark.parametrize(
    "word,key",
    [
        ("A lot", "A-LOT"),
        ("Thank You", "THANK-YOU"),
        ("What Are You Doing?", "WHAT-ARE-YOU-DOING"),
        ("Mother-In-Law", "MOTHER-IN-LAW"),
        ("Don't Know", "DONT-KNOW"),
        ("30", "30"),
    ],
)
def test_normalize_key(word, key):
    assert normalize_key(word) == key


def test_split_variant_only_strips_trailing_numbers_after_a_word():
    assert split_variant("Come 2") == ("Come", 2)
    assert split_variant("Come") == ("Come", None)
    assert split_variant("30") == ("30", None)


def test_variants_plain_wins_otherwise_lowest_number_and_others_get_suffixes():
    m, r = build_manifest([entry("No"), entry("No 2"), entry("Come 3"), entry("Come 1"), entry("Come 2")])
    assert {k: v["src"] for k, v in m["clips"].items()} == {
        "NO": "no.mp4",
        "NO-2": "no_2.mp4",
        "COME": "come_1.mp4",
        "COME-2": "come_2.mp4",
        "COME-3": "come_3.mp4",
    }
    assert r["variant_defaults"]["COME"] == {"default": 1, "others": [2, 3]}
    assert r["variant_defaults"]["NO"]["default"] == "plain"


def test_prefer_picks_another_default_and_ignores_unknown_numbers():
    entries = [entry("Come 1"), entry("Come 2")]
    m, _ = build_manifest(entries, {"COME": 2})
    assert m["clips"]["COME"]["src"] == "come_2.mp4" and m["clips"]["COME-1"]["src"] == "come_1.mp4"
    m, _ = build_manifest(entries, {"COME": 9})
    assert m["clips"]["COME"]["src"] == "come_1.mp4"


def test_letters_go_to_the_letters_map_and_are_not_clips():
    m, _ = build_manifest([entry("A", "a.mp4", "Alphabet"), entry("B", "b.mp4", "Alphabet"), entry("Hello")])
    assert m["letters"] == {"A": {"src": "a.mp4"}, "B": {"src": "b.mp4"}}
    assert list(m["clips"]) == ["HELLO"]


def test_missing_files_bad_keys_and_collisions_are_reported_not_fatal():
    m, r = build_manifest(
        [entry("Here"), entry("Gone"), entry("???"), entry("Thank You", "a.mp4"), entry("Thank-You", "b.mp4")],
        exists=lambda v: v != "gone.mp4",
    )
    assert r["missing_files"] == ["gone.mp4"] and r["bad_keys"] == ["???"]
    assert m["clips"]["THANK-YOU"]["src"] == "a.mp4" and len(r["collisions"]) == 1


def test_coverage_separates_clips_spellable_names_and_missing():
    m, _ = build_manifest(
        [entry("Hello")] + [entry(ch, f"{ch.lower()}.mp4", "Alphabet") for ch in "ANA"]
    )
    cov = coverage(m, {"HELLO": 3, "ANA": 1, "SCHOOL": 2, "0712": 1})
    assert cov == {"covered": ["HELLO"], "fingerspelled": ["ANA"], "missing": ["SCHOOL", "0712"]}


def test_number_words_also_get_a_digit_key():
    m, _ = build_manifest([entry("Thirty", category="Numbers"), entry("Five 2", category="Numbers"), entry("Five", category="Numbers")])
    assert m["clips"]["30"] == m["clips"]["THIRTY"] and m["clips"]["5"]["src"] == "five.mp4"


def test_parse_prefer_validates():
    assert parse_prefer(["come=2", "Thank You=3"]) == {"COME": 2, "THANK-YOU": 3}
    with pytest.raises(SystemExit):
        parse_prefer(["COME"])


def test_eval_glosses_reads_both_sets(tmp_path):
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [{"signs": "YOU[brow-up] NAME[brow-up]"}]}), encoding="utf-8")
    (tmp_path / "holdout.json").write_text(json.dumps({"cases": [{"signs": "YOU"}, {"signs": ""}]}), encoding="utf-8")
    assert eval_glosses(tmp_path) == {"YOU": 2, "NAME": 1}


def test_src_callback_prefixes_every_path():
    m, _ = build_manifest([entry("Hello"), entry("A", "a.mp4", "Alphabet")], src=lambda v: "ksl-dictionary/videos/" + v)
    assert m["clips"]["HELLO"]["src"] == "ksl-dictionary/videos/hello.mp4"
    assert m["letters"]["A"]["src"] == "ksl-dictionary/videos/a.mp4"


def test_cli_writes_manifest_only_for_files_present(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([entry("Hello"), entry("Gone")]), encoding="utf-8")
    videos = tmp_path / "ksl-dictionary" / "videos"
    videos.mkdir(parents=True)
    (videos / "hello.mp4").write_bytes(b"x")
    out = tmp_path / "manifest.json"
    monkeypatch.setattr("sys.argv", ["x", str(labels), "--videos", str(videos), "--out", str(out)])
    assert main() == 0
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["clips"] == {"HELLO": {"src": "ksl-dictionary/videos/hello.mp4"}}
    assert "1 entries skipped" in capsys.readouterr().out


def test_cli_rejects_clips_outside_the_manifest_folder(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.json"
    labels.write_text("[]", encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "site").mkdir()
    monkeypatch.setattr(
        "sys.argv", ["x", str(labels), "--videos", str(tmp_path / "elsewhere"), "--out", str(tmp_path / "site" / "manifest.json")]
    )
    assert main() == 2 and "inside the manifest's folder" in capsys.readouterr().err
