import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.gloss import Clause, Sign, normalize_gloss, signs_from_clauses
from app.llm import LLMTranslator, Settings, TranslationError
from app.main import create_app
from app.prompt import FEW_SHOTS, STRICT_VOCABULARY_RULE, build_messages
from app.vocab import DEFAULT_LEXICON, load_vocabulary, resolve_vocabulary


def test_markers_cover_every_sign_of_a_question():
    wh = signs_from_clauses([Clause(kind="wh-question", glosses=["your", "name", "what"])])
    assert wh == [Sign(gloss="YOU", nmm="brow-down"), Sign(gloss="NAME", nmm="brow-down"), Sign(gloss="WHAT", nmm="brow-down")]
    yn = signs_from_clauses([Clause(kind="yn-question", glosses=["you", "my-friend"])])
    assert [s.nmm for s in yn] == ["brow-up"] * 3 and [s.gloss for s in yn] == ["YOU", "MY", "FRIEND"]


def test_statement_markers_and_aliases():
    signs = signs_from_clauses(
        [Clause(kind="statement", glosses=["yes", "i", "love", "my", "house", "not", "thank-you"]), Clause(kind="weird", glosses=["no"])]
    )
    assert signs == [
        Sign(gloss="YES", nmm="head-nod"),
        Sign(gloss="ME"),
        Sign(gloss="LOVE"),
        Sign(gloss="MY"),
        Sign(gloss="HOME"),
        Sign(gloss="NOT", nmm="head-shake"),
        Sign(gloss="THANK-YOU"),
        Sign(gloss="NO", nmm="head-shake"),
    ]


def test_negation_keeps_head_shake_inside_a_question():
    signs = signs_from_clauses([Clause(kind="yn-question", glosses=["you", "want", "not"])])
    assert [s.nmm for s in signs] == ["brow-up", "brow-up", "head-shake"]


def test_few_shots_are_normalized_and_consistent():
    for spoken, clauses in FEW_SHOTS:
        for clause in clauses:
            assert clause.kind in {"statement", "wh-question", "yn-question"}, spoken
            assert clause.glosses == [g for raw in clause.glosses for g in normalize_gloss(raw)], spoken
            if clause.kind == "wh-question":
                assert clause.glosses[-1] in {"WHAT", "WHERE", "HOW", "WHO", "WHY", "WHEN"}, spoken


def test_build_messages_layout():
    msgs = build_messages(["NAME", "YOU"], "hi there")
    assert len(msgs) == 2 + 2 * len(FEW_SHOTS)
    assert msgs[0]["role"] == "system" and "NAME, YOU" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "hi there"}
    assert json.loads(msgs[2]["content"]) == {"clauses": [{"kind": "statement", "glosses": ["HELLO", "MY", "NAME", "JESSE"]}]}
    assert json.loads(msgs[-2]["content"]) == {"clauses": []}


@pytest.fixture(autouse=True)
def _no_captured_signs(tmp_path, monkeypatch):
    """Keep vocabulary tests independent of a real web/public/avatar-signs.json."""
    monkeypatch.setenv("AVATAR_SIGNS_PATH", str(tmp_path / "no-avatar-signs.json"))
    monkeypatch.setenv("AVATAR_SIGNS_LOCAL_PATH", str(tmp_path / "no-avatar-signs.local.json"))
    monkeypatch.delenv("INCLUDE_VIDEO_VOCAB", raising=False)
    monkeypatch.delenv("SIGNER_VIDEO_ONLY", raising=False)


def test_vocabulary_comes_from_the_lexicon():
    assert DEFAULT_LEXICON.exists()
    vocab = load_vocabulary()
    assert {"HELLO", "THANK-YOU", "WHAT"} <= set(vocab)
    assert vocab == sorted(vocab)


def test_missing_lexicon_gives_empty_vocabulary(tmp_path):
    assert load_vocabulary(tmp_path / "nope.ts", tmp_path / "nope.json") == []


def test_vocabulary_includes_signer_video_glosses(tmp_path):
    lexicon = tmp_path / "lexicon.ts"
    lexicon.write_text('{ gloss: "HELLO", duration: 1 }, { gloss: "NOT", duration: 1 }', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"clips": {"not": {"src": "n.mp4"}, "WHO": {"src": "w.mp4"}}, "letters": {"A": {"src": "a.mp4"}}}', encoding="utf-8")
    assert load_vocabulary(lexicon, manifest, include_video=True) == ["HELLO", "NOT", "WHO"]
    assert load_vocabulary(lexicon, manifest) == ["HELLO", "NOT"]  # manifest glosses are opt-in


def test_vocabulary_includes_captured_avatar_signs(tmp_path):
    lexicon = tmp_path / "lexicon.ts"
    lexicon.write_text('{ gloss: "HELLO" }', encoding="utf-8")
    captured = tmp_path / "avatar-signs.json"
    captured.write_text('{"signs": [{"gloss": "welcome", "duration": 1, "keyframes": []}, {"oops": 1}, 5]}', encoding="utf-8")
    assert load_vocabulary(lexicon, tmp_path / "none.json", captured=captured) == ["HELLO", "WELCOME"]
    captured.write_text('{"signs": 3}', encoding="utf-8")
    assert load_vocabulary(lexicon, tmp_path / "none.json", captured=captured) == ["HELLO"]


@pytest.mark.parametrize("content", ["not json", "[]", '{"clips": 5}', '{"clips": null}'])
def test_bad_manifest_is_ignored(tmp_path, content):
    lexicon = tmp_path / "lexicon.ts"
    lexicon.write_text('{ gloss: "HELLO" }', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(content, encoding="utf-8")
    assert load_vocabulary(lexicon, manifest) == ["HELLO"]


def _vocab_files(tmp_path, manifest_content='{"clips": {"WHO": {"src": "w.mp4"}, "NOT": {"src": "n.mp4"}}}'):
    lexicon = tmp_path / "lexicon.ts"
    lexicon.write_text('{ gloss: "HELLO" }, { gloss: "NOT" }', encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    if manifest_content is not None:
        manifest.write_text(manifest_content, encoding="utf-8")
    return lexicon, manifest


def test_video_only_vocabulary_drops_avatar_only_glosses(tmp_path):
    lexicon, manifest = _vocab_files(tmp_path)
    assert resolve_vocabulary(lexicon, manifest, video_only=True) == (["NOT", "WHO"], True)
    assert resolve_vocabulary(lexicon, manifest, video_only=False) == (["HELLO", "NOT"], False)
    assert resolve_vocabulary(lexicon, manifest, video_only=False, include_video=True) == (["HELLO", "NOT", "WHO"], False)


def test_default_vocabulary_ignores_a_huge_manifest_but_reads_local_avatar_signs(tmp_path, monkeypatch):
    lexicon, manifest = _vocab_files(tmp_path)
    manifest.write_text(json.dumps({"clips": {f"WORD{i}": {"src": "x.mp4"} for i in range(4000)}}), encoding="utf-8")
    local = tmp_path / "local.json"
    local.write_text('{"signs": [{"gloss": "WELCOME", "duration": 1, "keyframes": []}]}', encoding="utf-8")
    monkeypatch.setenv("AVATAR_SIGNS_LOCAL_PATH", str(local))
    assert load_vocabulary(lexicon, manifest) == ["HELLO", "NOT", "WELCOME"]
    monkeypatch.setenv("INCLUDE_VIDEO_VOCAB", "1")
    assert len(load_vocabulary(lexicon, manifest)) == 4003


def test_video_only_without_manifest_falls_back_to_everything(tmp_path):
    lexicon, manifest = _vocab_files(tmp_path, manifest_content=None)
    assert resolve_vocabulary(lexicon, manifest, video_only=True) == (["HELLO", "NOT"], False)
    lexicon, manifest = _vocab_files(tmp_path, manifest_content='{"clips": {}}')
    assert resolve_vocabulary(lexicon, manifest, video_only=True) == (["HELLO", "NOT"], False)


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("ON", True), ("", False), ("0", False), ("no", False)])
def test_video_only_env_switch(tmp_path, monkeypatch, value, expected):
    lexicon, manifest = _vocab_files(tmp_path)
    monkeypatch.setenv("SIGNER_VIDEO_ONLY", value)
    assert resolve_vocabulary(lexicon, manifest)[1] is expected


def test_strict_rule_is_only_added_when_asked():
    assert STRICT_VOCABULARY_RULE not in build_messages(["A"], "hi")[0]["content"]
    strict = build_messages(["A"], "hi", strict=True)
    assert STRICT_VOCABULARY_RULE in strict[0]["content"] and len(strict) == len(build_messages(["A"], "hi"))


async def test_llm_translator_passes_strict_to_the_prompt():
    client = FakeClient('{"clauses": []}')
    await LLMTranslator(SETTINGS, ["A"], client=client, strict=True).translate("hello")
    assert STRICT_VOCABULARY_RULE in client.calls[0]["messages"][0]["content"]


class FakeClient:
    def __init__(self, content=None, error=None):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._content, self._error = content, error

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))])


SETTINGS = Settings("https://x", "k", "v", "gpt")


async def test_llm_translator_parses_clauses_and_derives_markers():
    client = FakeClient('{"clauses":[{"kind":"statement","glosses":["me","love"]},{"kind":"wh-question","glosses":["you","what"]}]}')
    tr = LLMTranslator(SETTINGS, ["YOU"], client=client)
    assert await tr.translate("I love. What about you?") == [
        Sign(gloss="ME"),
        Sign(gloss="LOVE"),
        Sign(gloss="YOU", nmm="brow-down"),
        Sign(gloss="WHAT", nmm="brow-down"),
    ]
    call = client.calls[0]
    assert call["model"] == "gpt" and call["temperature"] == 0 and call["messages"][-1]["content"] == "I love. What about you?"


async def test_llm_translator_skips_blank_input():
    client = FakeClient("{}")
    assert await LLMTranslator(SETTINGS, [], client=client).translate("  ") == []
    assert client.calls == []


@pytest.mark.parametrize("client", [FakeClient("not json"), FakeClient('{"nope":1}'), FakeClient(error=RuntimeError("boom"))])
async def test_llm_translator_errors_are_wrapped(client):
    with pytest.raises(TranslationError):
        await LLMTranslator(SETTINGS, [], client=client).translate("hello")


class StubTranslator:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    async def translate(self, text):
        if self.error:
            raise self.error
        return self.result


def test_api_translate_omits_missing_nmm():
    stub = StubTranslator([Sign(gloss="HELLO"), Sign(gloss="WHAT", nmm="brow-down")])
    r = TestClient(create_app(stub)).post("/translate", json={"text": "hi"})
    assert r.status_code == 200
    assert r.json() == {"signs": [{"gloss": "HELLO"}, {"gloss": "WHAT", "nmm": "brow-down"}]}


def test_api_error_mapping():
    c = TestClient(create_app(StubTranslator(error=TranslationError("bad"))))
    assert c.post("/translate", json={"text": "hi"}).status_code == 502
    assert c.post("/translate", json={}).status_code == 422


def test_api_unconfigured_returns_503(monkeypatch):
    monkeypatch.setattr("app.main.default_translator", lambda: None)
    c = TestClient(create_app())
    assert c.get("/health").json() == {"ok": True, "configured": False}
    assert c.post("/translate", json={"text": "hi"}).status_code == 503
