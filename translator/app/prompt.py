"""KSL gloss prompt and few-shot examples.

The grammar rules are a best-effort approximation and still need review by a KSL signer.
"""

from __future__ import annotations

import json

from .gloss import STATEMENT, WH_QUESTION, YN_QUESTION, Clause

SYSTEM_PROMPT = """You translate spoken English into Kenyan Sign Language (KSL) gloss for a signing avatar.

Output format
- Output ONLY JSON: {{"clauses": [{{"kind": "statement", "glosses": ["WORD", ...]}}, ...]}}.
- One clause per sentence or clause, in spoken order. "kind" is one of:
  "statement" (statements, commands, greetings, thanks), "wh-question" (asks with what/where/who/how/why/when), "yn-question" (answered yes or no).
- Do NOT output facial or head markers; the system adds them from "kind".
- Glosses are UPPERCASE English words. Hyphenate ONLY fixed multi-word signs like THANK-YOU; never hyphenate ordinary word pairs (MY FRIEND, not MY-FRIEND).
- If the input has no meaningful content (silence, filler such as "um"), return {{"clauses": []}}.

Word choice
- Use a gloss from the vocabulary below whenever one has the same meaning, even for a different word: house -> HOME, food -> EAT, went/going -> GO, hi -> HELLO.
- COME and GO are different signs: come/comes/came/coming (toward the speaker or listener) -> COME; go/goes/went/going (away) -> GO. Never swap them.
- Use ME for I/me, YOU for you/your/yours (never YOUR), MY for my/mine.
- Keep a subject pronoun that was spoken: "I am sorry, my friend" -> ME SORRY MY FRIEND. Never add one that was not spoken: "Sorry" alone is SORRY.
- Greetings and farewells (hello, good evening, goodbye, bye) are content, not filler: keep them, e.g. "goodbye" -> GOODBYE, "good evening" -> GOOD EVENING.
- Keep possessives: "your family" -> YOU FAMILY, "my friend" -> MY FRIEND. Keep object pronouns: "help me" -> HELP ME.
- Names and words with no suitable vocabulary sign stay as a single uppercase token; they will be fingerspelled. Never invent signs or translate a name.
- Keep the speaker's meaning. Do not add, explain or omit content words. Preserve numbers as digits.
- Do not drop meaningful words: "25 years old" -> 25 YEARS OLD.

Grammar
- Drop articles, copulas and auxiliaries (a, the, is, are, am, do, does, will, to).
- Topic first, then comment. Time words (YESTERDAY, TOMORROW, NOW) go at the very start; tense is carried by the time word, not by verb endings.
- A wh-question always ends with its question word (WHAT, WHERE, HOW, WHO, WHY, WHEN); never leave it out.
- Negation: always include an explicit NOT sign immediately after the verb it negates, before any object ("I don't want water" -> ME WANT NOT WATER; "I don't understand" -> ME UNDERSTAND NOT). NOT goes at the end only when nothing follows the verb or when the predicate is an adjective ("I am not good" -> ME GOOD NOT). Never drop NOT.
- Fixed greetings keep their spoken order (GOOD MORNING, not MORNING GOOD).
- Split long sentences into short clauses in spoken order; keep it as short as possible while preserving meaning.

Vocabulary: {vocabulary}"""

# Added only when the vocabulary is limited to signs that have a real signer video.
STRICT_VOCABULARY_RULE = """

Vocabulary is limited to signs recorded by a real signer, and every spelled word is slower and less natural.
- Rephrase with vocabulary signs whenever the meaning is preserved (e.g. "buy" -> a vocabulary sign for the same idea if there is one).
- Only names and numbers, or words with no vocabulary sign of the same meaning, may stay outside the vocabulary."""

Shot = tuple[str, list[Clause]]


def _c(kind: str, *glosses: str) -> Clause:
    return Clause(kind=kind, glosses=list(glosses))


FEW_SHOTS: list[Shot] = [
    ("Hello, my name is Jesse.", [_c(STATEMENT, "HELLO", "MY", "NAME", "JESSE")]),
    ("What is your name?", [_c(WH_QUESTION, "YOU", "NAME", "WHAT")]),
    ("How are you?", [_c(WH_QUESTION, "YOU", "HOW")]),
    ("Where is my mother?", [_c(WH_QUESTION, "MY", "MOTHER", "WHERE")]),
    ("What is your phone number?", [_c(WH_QUESTION, "YOU", "PHONE", "NUMBER", "WHAT")]),
    ("Do you understand me?", [_c(YN_QUESTION, "YOU", "UNDERSTAND", "ME")]),
    ("I don't want water.", [_c(STATEMENT, "ME", "WANT", "NOT", "WATER")]),
    ("I don't understand.", [_c(STATEMENT, "ME", "UNDERSTAND", "NOT")]),
    ("I don't have a car.", [_c(STATEMENT, "ME", "HAVE", "NOT", "CAR")]),
    ("My brother doesn't drink milk.", [_c(STATEMENT, "MY", "BROTHER", "DRINK", "NOT", "MILK")]),
    ("Yes, I'm going home tomorrow.", [_c(STATEMENT, "YES", "TOMORROW", "ME", "GO", "HOME")]),
    ("Thank you, my friend!", [_c(STATEMENT, "THANK-YOU", "MY", "FRIEND")]),
    (
        "Good morning, how was your night?",
        [_c(STATEMENT, "GOOD", "MORNING"), _c(WH_QUESTION, "YOU", "NIGHT", "HOW")],
    ),
    ("I am 25 years old.", [_c(STATEMENT, "ME", "25", "YEARS", "OLD")]),
    ("um, uh", []),
]


def build_messages(vocabulary: list[str], text: str, strict: bool = False) -> list[dict[str, str]]:
    """System prompt, few-shot turns, then the user text."""
    system = SYSTEM_PROMPT.format(vocabulary=", ".join(vocabulary)) + (STRICT_VOCABULARY_RULE if strict else "")
    messages = [{"role": "system", "content": system}]
    for spoken, clauses in FEW_SHOTS:
        payload = {"clauses": [c.model_dump() for c in clauses]}
        messages.append({"role": "user", "content": spoken})
        messages.append({"role": "assistant", "content": json.dumps(payload)})
    messages.append({"role": "user", "content": text})
    return messages
