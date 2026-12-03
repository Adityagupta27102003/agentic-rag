"""Evaluation harness.

Two levels:
  * retrieval  - offline, no API key. Recall@k: did the right document appear in the top k?
  * end-to-end - runs the full agent and scores each answer:
       - keyword match  : does the answer contain the expected facts?
       - abstention     : does the agent refuse when the KB has no answer?
       - citation valid : do all [cited ids] exist among the retrieved passages?
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .retriever import Retriever


@dataclass
class Case:
    question: str
    sources: list[str]
    must_include: list[str]

    @property
    def answerable(self) -> bool:
        return bool(self.sources)


def load_cases(path: Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_recall(retriever: Retriever, cases: list[Case], k: int = 5) -> tuple[float, list[tuple[str, bool]]]:
    rows = []
    for c in cases:
        if not c.answerable:
            continue
        hit_sources = {chunk.source for chunk in retriever.search(c.question, k=k)}
        rows.append((c.question, bool(hit_sources & set(c.sources))))
    return sum(ok for _, ok in rows) / max(len(rows), 1), rows


CITATION = re.compile(r"\[([^\[\]]+?#\d+)\]")


def score_answer(case: Case, result: dict) -> dict:
    answer = result.get("answer", "")
    found = bool(result.get("found_answer"))
    cited = set(CITATION.findall(answer))
    valid_ids = {c.id for c in result.get("context") or []}
    if case.answerable:
        correct = found and all(kw.lower() in answer.lower() for kw in case.must_include)
    else:
        correct = not found
    return {
        "question": case.question,
        "correct": correct,
        "citations_valid": cited <= valid_ids,
        "cited": bool(cited) or not case.answerable,
        "steps": len(result.get("trace", [])),
    }


def run_end_to_end(graph, cases: list[Case]) -> list[dict]:
    rows = []
    for case in cases:
        start = time.perf_counter()
        result = graph.invoke({"question": case.question})
        row = score_answer(case, result)
        row["seconds"] = round(time.perf_counter() - start, 1)
        rows.append(row)
    return rows
