"""Offline tests: retrieval quality on the sample corpus + graph control flow with fake LLMs."""

from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from agentic_rag.evaluate import Case, load_cases, retrieval_recall, score_answer
from agentic_rag.graph import Answer, Grades, Grounding, Rewrite, Route, build_graph
from agentic_rag.retriever import BM25Retriever, chunk_text

DATA = Path(__file__).resolve().parent.parent / "data"
retriever = BM25Retriever.from_dir(DATA / "docs")


def test_chunking_keeps_headings():
    chunks = chunk_text("a.md", "# Title\nintro\n\n## Part\n" + "para\n\n" * 3)
    assert [c.heading for c in chunks] == ["Title", "Part"]
    assert chunks[1].id == "a.md#1"


def test_retrieval_recall_on_golden_set():
    recall, rows = retrieval_recall(retriever, load_cases(DATA / "eval.jsonl"), k=5)
    misses = [q for q, ok in rows if not ok]
    assert recall >= 0.9, misses


def fake(value):
    return RunnableLambda(lambda _: value)


def make_graph(**overrides):
    parts = dict(
        retriever=retriever,
        router=fake(Route(action="retrieve")),
        grader=RunnableLambda(lambda msgs: Grades(relevant_ids=[retriever.search("PTO days per year", 1)[0].id])),
        rewriter=fake(Rewrite(query="unused")),
        generator=RunnableLambda(lambda msgs: Answer(answer=f"21 days [{retriever.search('PTO days per year', 1)[0].id}]", found_answer=True)),
        checker=fake(Grounding(grounded=True)),
        chat=fake(AIMessage("Hi!", response_metadata={})),
    )
    parts.update(overrides)
    return build_graph(**parts)


def test_happy_path_cites_retrieved_chunk():
    out = make_graph().invoke({"question": "How many PTO days per year?"})
    score = score_answer(Case("q", ["employee-handbook.md"], ["21"]), out)
    assert score["correct"] and score["cited"] and score["citations_valid"]


def test_direct_route_skips_retrieval():
    out = make_graph(router=fake(Route(action="direct"))).invoke({"question": "hello"})
    assert out["answer"] == "Hi!"
    assert "candidates" not in out


def test_rewrites_then_abstains_when_nothing_relevant():
    out = make_graph(grader=fake(Grades(relevant_ids=[]))).invoke({"question": "stock price?"})
    assert out["rewrites"] == 2
    assert out["found_answer"] is False
    assert score_answer(Case("q", [], []), out)["correct"]


def test_regenerates_when_grounding_fails():
    calls = []

    def checker(_):
        calls.append(1)
        return Grounding(grounded=len(calls) > 1, unsupported_claims=["made up"])

    out = make_graph(checker=RunnableLambda(checker)).invoke({"question": "PTO?"})
    assert out["generations"] == 2
    assert out["grounded"]
