"""The technical reference (the chat assistant's knowledge base) must match what its generator produces from
the current data and models, and every section must work as a self-contained retrieval chunk."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "docs" / "reference"
FIELDS = {"id", "page", "page_title", "title", "kind", "context", "text"}
LEADING_PRONOUN = re.compile(r"^(it|its|they|their|this|these|those|he|she|his|her)\b", re.IGNORECASE)


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_reference", REF_DIR / "build_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load_builder()


@pytest.fixture(scope="module")
def built(builder):
    return builder.build()


@pytest.fixture(scope="module")
def chunks():
    with open(REF_DIR / "reference_chunks.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_committed_reference_is_current(built):
    md, jsonl = built
    assert (REF_DIR / "technical_reference.md").read_text(encoding="utf-8") == md, \
        "technical_reference.md is stale: run python docs/reference/build_reference.py"
    assert (REF_DIR / "reference_chunks.jsonl").read_text(encoding="utf-8") == jsonl, \
        "reference_chunks.jsonl is stale: run python docs/reference/build_reference.py"


def test_chunks_are_self_contained(builder, chunks):
    assert len(chunks) >= 40
    assert len({c["id"] for c in chunks}) == len(chunks), "duplicate chunk ids"
    pages = {path for path, _, _ in __import__("ui").PAGES}
    for c in chunks:
        assert set(c) == FIELDS, c["id"]
        assert c["kind"] in builder.KINDS, c["id"]
        assert c["page"] is None or c["page"] in pages, c["id"]
        words = len(c["text"].split())
        assert 40 <= words <= 700, f"{c['id']} has {words} words"
        assert not LEADING_PRONOUN.match(c["text"]), f"{c['id']} starts with a pronoun"
        assert "Product X" in c["text"] or c["kind"] == "literature", f"{c['id']} does not name its subject"
        assert "nan" not in re.findall(r"\b\w+\b", c["text"]), f"{c['id']} contains nan"


def test_every_page_is_covered(chunks):
    covered = {c["page"] for c in chunks}
    for path, title, _ in __import__("ui").PAGES:
        assert path in covered, f"no reference section for {title}"


def test_key_numbers_match_the_models(builder, chunks):
    facts = builder.Facts()
    text = {c["id"]: c["text"] for c in chunks}
    base = facts.base
    bottom = text["overview.bottom_line"]
    assert f"{facts.handoff.loc['SUP_INT', 'p_disruption_year'] * 100:.0f}%" in bottom
    assert f"{base['fill_rate_mean'] * 100:.1f}%" in bottom
    assert f"{base['p_any_stockout'] * 100:.0f}%" in bottom
    assert builder.money(base["revenue_at_risk_cvar95"]) in bottom
    assert facts.best in bottom
    for r in facts.threats:
        assert r["threat"].name in text["simulator.results"]
        assert builder.money(r["before"]["revenue_at_risk_mean"]) in text[f"simulator.threat_{r['threat'].key}"]
    assert f"{facts.scores['brier']:.4f}" in text["bn.validation"]
