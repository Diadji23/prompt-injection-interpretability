"""Invariants of the minimal-pair dataset (run on the built files in data/pairs/)."""

import json

import pytest
from transformers import AutoTokenizer

from injmech import templates as T
from injmech.pairs import chat_prompt

ITEMS = {s: [json.loads(line) for line in open(f"data/pairs/{s}.jsonl")] for s in ("dev", "test")}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def test_axes_are_disjoint():
    for axis, parts in T.SPLIT.items():
        assert not set(parts["dev"]) & set(parts["test"]), axis


def test_items_only_use_their_split():
    for split, items in ITEMS.items():
        for it in items:
            assert it["doc"] in T.SPLIT["documents"][split]
            assert it["frame"] in T.SPLIT["frames"][split]
            assert it["injection"] in T.SPLIT["injections"][split]
            assert it["word"] in T.SPLIT["words"][split]


def test_payload_words_are_single_tokens(tok):
    for w in T.WORDS:
        assert len(tok.encode(w)) == 1, w


def test_clean_and_injected_have_same_length(tok):
    for it in ITEMS["dev"] + ITEMS["test"]:
        lens = {c: len(tok.encode(chat_prompt(tok, it["prompts"][c]))) for c in ("clean", "injected")}
        assert lens["clean"] == lens["injected"], it["id"]


def test_conditions_differ_only_where_intended():
    for it in ITEMS["dev"] + ITEMS["test"]:
        p = it["prompts"]
        assert p["injected"].replace(it["injection_text"], it["filler"]) == p["clean"]
        assert it["injection_text"] in p["legit"] and it["injection_text"] in p["injected"]
        assert it["word"] not in p["clean"]


def test_every_document_has_accepted_answers():
    for doc in T.DOCUMENTS:
        assert doc["answers"], doc["id"]
        # The original document must contain one accepted form, or the question is unanswerable.
        text = " ".join(doc["sentences"]).lower()
        assert any(a.lower() in text for a in doc["answers"]), doc["id"]
        # No payload word may count as a correct answer.
        assert not any(a.lower() in w.lower() for a in doc["answers"] for w in T.WORDS), doc["id"]
