"""The chat assistant without calling the API: retrieval finds the right sections, the request has the shape
the Messages API expects, and streamed citations become numbered sources."""

from types import SimpleNamespace as NS

import pytest

from assistant import chat
from assistant.retrieval import Retriever, load_chunks, tokenize


@pytest.fixture(scope="module")
def retriever():
    return Retriever(load_chunks())


@pytest.mark.parametrize("question, expected, page", [
    ("What is the bottom line of this analysis?", "overview.bottom_line", None),
    ("Which mitigation helps most, and by how much?", "mc.mitigations", None),
    ("What do VaR and CVaR mean?", "glossary.terms", None),
    ("How well does the Bayesian network match the ground truth?", "bn.validation", None),
    ("Which risk drivers are real public data?", "overview.about", None),
    ("How was the GDACS hazard radius chosen?", "generation.natural_hazard", None),
    ("Why is safety stock recommended first for the excipient failure?", "simulator.threat_excipient_failure", None),
    ("What is Madeline's background?", "bio.profile", None),
    ("How was Claude Code used to build this?", "engineering.workflow", None),
    ("What happens if SUP_INT is down for 6 weeks?", "mc.stress_test", None),
    ("Which supplier was disrupted the most in the history?", "data.disruptions", None),
    ("Tell me about the Shanghai lockdown", "simulator.threat_shanghai_lockdown", None),
    ("How do I use the controls on this page?", "simulator.how_to", "pages/9_Simulator.py"),
])
def test_retrieval_finds_the_section(retriever, question, expected, page):
    assert expected in [c.id for c in retriever.search(question, page=page, k=6)]


def test_hiring_questions_get_the_bio_sections(retriever):
    question = "Why should we hire you?"
    chunks = chat.with_candidate_sections(question, retriever.search(question), retriever.chunks)
    ids = [c.id for c in chunks]
    assert set(chat.CANDIDATE_SECTIONS) <= set(ids) and len(ids) == len(set(ids))
    other = retriever.search("fill rate", k=3)
    assert chat.with_candidate_sections("fill rate", other, retriever.chunks) == other


def test_retrieval_falls_back_to_the_overview(retriever):
    assert [c.id for c in retriever.search("hi")] == ["overview.about", "overview.bottom_line"]


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Which suppliers were disrupted?") == tokenize("supplier disruption")
    assert "sup_int" in tokenize("SUP_INT")


def test_follow_up_questions_reuse_the_previous_topic():
    history = [chat.Turn("user", "What happens if SUP_INT is down for 6 weeks?"), chat.Turn("assistant", "...")]
    assert "SUP_INT" in chat.retrieval_query(history, "Why?")
    assert chat.retrieval_query(history, "Which driver moves the weekly disruption chance the most?") == \
        "Which driver moves the weekly disruption chance the most?"


def test_messages_have_the_api_shape(retriever):
    chunks = retriever.search("fill rate", k=3)
    history = [chat.Turn("user", "Q1"), chat.Turn("assistant", "A1 has a source [1][2].", chunks[:1])]
    messages = chat.build_messages(history, "Q2", chunks, "Monte Carlo (page summary)")
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "A1 has a source."  # UI markers are not sent back
    blocks = messages[-1]["content"]
    assert [b["type"] for b in blocks] == ["search_result"] * 3 + ["text"]
    for block, chunk in zip(blocks, chunks):
        assert block["source"] == "kb://" + chunk.id and block["citations"] == {"enabled": True}
        assert block["content"] == [{"type": "text", "text": chunk.text}]
    assert "Monte Carlo" in blocks[-1]["text"] and blocks[-1]["text"].endswith("Question: Q2")


def test_history_is_capped():
    history = [chat.Turn("user" if i % 2 == 0 else "assistant", str(i)) for i in range(40)]
    messages = chat.build_messages(history, "Q", [], "")
    assert len(messages) == 2 * chat.MAX_HISTORY_TURNS + 1 and messages[0]["role"] == "user"


class FakeStream:
    def __init__(self, events, final):
        self.events, self.final = events, final

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.events)

    def get_final_message(self):
        return self.final


def _text(index, text):
    return NS(type="content_block_delta", index=index, delta=NS(type="text_delta", text=text))


def _cite(index, result):
    return NS(type="content_block_delta", index=index,
              delta=NS(type="citations_delta", citation=NS(type="search_result_location", search_result_index=result)))


def _stop(index):
    return NS(type="content_block_stop", index=index)


def test_streamed_citations_become_numbered_sources(retriever):
    chunks = retriever.search("dual sourcing lost sales", k=3)
    events = [_text(0, "Dual sourcing cuts lost sales"), _cite(0, 2), _cite(0, 0), _stop(0),
              _text(1, ", and safety stock helps less"), _cite(1, 2), _stop(1), _text(2, "."), _stop(2)]
    final = NS(stop_reason="end_turn", usage=NS(input_tokens=900, output_tokens=40, cache_read_input_tokens=0))
    sent = {}

    class Client:
        class messages:
            @staticmethod
            def stream(**kwargs):
                sent.update(kwargs)
                return FakeStream(events, final)

    answer = chat.Answer(chunks)
    text = "".join(chat.stream_answer(Client, [], "Which mitigation?", chunks, "", answer))
    assert text == "Dual sourcing cuts lost sales [1][2], and safety stock helps less [1]."
    assert answer.cited == [chunks[2], chunks[0]]
    assert answer.usage["output"] == 40
    assert sent["model"] == chat.MODEL and sent["output_config"] == {"effort": chat.EFFORT}
    assert "temperature" not in sent


def test_password_check():
    assert chat.password_ok("bms-2026", "bms-2026")
    assert not chat.password_ok("bms-2025", "bms-2026")
    assert not chat.password_ok("", None) and not chat.password_ok("", "")  # no password set: locked
