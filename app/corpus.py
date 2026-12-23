"""Load and clean the 20 Newsgroups corpus.

scikit-learn is used only to download/parse the archive (it arrives as a
dependency of sentence-transformers); the engine in `vectorforge/` never imports it.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_CHARS = 50  # shorter posts ("thanks!", signatures) carry no searchable meaning


@dataclass(frozen=True)
class Doc:
    doc_id: int          # position in the cleaned corpus; also the id stored in the index
    category: str        # newsgroup name, e.g. "sci.space"
    text: str


def clean(texts: list[str], categories: list[str], min_chars: int = MIN_CHARS) -> list[Doc]:
    """Strip whitespace, drop short posts and exact duplicates, number what is left."""
    if len(texts) != len(categories):
        raise ValueError("texts and categories must have the same length")
    seen: set[str] = set()
    docs: list[Doc] = []
    for text, cat in zip(texts, categories):
        text = " ".join(text.split())  # collapse newlines/indentation; the model ignores layout
        if len(text) < min_chars or text in seen:
            continue
        seen.add(text)
        docs.append(Doc(len(docs), cat, text))
    return docs


def load_newsgroups(limit: int | None = None) -> list[Doc]:
    from sklearn.datasets import fetch_20newsgroups  # local import: optional dependency

    raw = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                             random_state=0, shuffle=True)
    names = raw.target_names
    docs = clean(list(raw.data), [names[t] for t in raw.target])
    return docs[:limit] if limit else docs
