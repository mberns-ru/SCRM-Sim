"""BM25 retrieval over the technical reference chunks.

The knowledge base is small (about 60 self-contained sections), so a lexical ranker is enough, needs no
embedding model or API call, and is deterministic and testable. Titles count twice, and sections from the
page the reader is on get a modest boost so that "what does this chart show?" finds the right page.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

CHUNKS_FILE = Path(__file__).resolve().parents[1] / "docs" / "reference" / "reference_chunks.jsonl"
K1, B = 1.5, 0.75
PAGE_BOOST = 1.3
STOPWORDS = set(
    "a an and are as at be by can could do does for from has have how i if in is it its me my of on or our "
    "so than that the their them then there these they this to was we were what when where which who why "
    "will with would you your about into over under more most much many any some".split()
)
TOKEN = re.compile(r"[a-z0-9_]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    out = []
    for tok in TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        # Light stemming so "suppliers"/"supplier", "disrupted"/"disruption" and "sourcing"/"sourced" meet.
        for suffix in ("ions", "ion", "ing", "ed", "es", "s"):
            if len(tok) > 4 and tok.endswith(suffix) and not tok.endswith("ss"):
                tok = tok[: -len(suffix)]
                break
        out.append(tok)
    return out


@dataclass(frozen=True)
class Chunk:
    id: str
    page: str | None
    page_title: str
    title: str
    kind: str
    context: str
    text: str


def load_chunks(path: Path = CHUNKS_FILE) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.docs = [Counter(tokenize(f"{c.title} {c.title} {c.page_title} {c.text}")) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str, page: str | None = None) -> list[float]:
        terms = tokenize(query)
        out = []
        for chunk, doc, length in zip(self.chunks, self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.avg_len))
            if page and chunk.page == page:
                s *= PAGE_BOOST
            out.append(s)
        return out

    def search(self, query: str, page: str | None = None, k: int = 6) -> list[Chunk]:
        """The k best sections for the query (fewer if fewer match at all)."""
        scored = sorted(zip(self.scores(query, page), range(len(self.chunks))), key=lambda x: (-x[0], x[1]))
        hits = [self.chunks[i] for s, i in scored[:k] if s > 0]
        if not hits:  # nothing matched (e.g. "hi"): fall back to the project overview sections
            hits = [c for c in self.chunks if c.id.startswith("overview.")][:2]
        return hits
