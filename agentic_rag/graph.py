"""Self-correcting (agentic) RAG graph.

route --direct--> direct_answer -> END
  |
  +--retrieve--> retrieve -> grade --relevant--> generate -> check_grounding --ok--> END
                   ^          |                     ^              |
                   |          +--none--> rewrite    +--unsupported-+
                   +------------------------+

Each arrow is a decision the agent makes, rather than a fixed retrieve-then-generate chain:
  * skip retrieval when it is not needed,
  * throw away irrelevant passages,
  * rewrite the query when retrieval fails,
  * check its own answer for hallucinations and retry,
  * abstain when the knowledge base does not have the answer.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import prompts
from .llm import check_refusal
from .retriever import Chunk, Retriever

# ---------------------------------------------------------------- schemas


class Route(BaseModel):
    action: Literal["retrieve", "direct"]


class Grades(BaseModel):
    relevant_ids: list[str] = Field(description="Ids of relevant passages")


class Rewrite(BaseModel):
    query: str


class Answer(BaseModel):
    answer: str = Field(description="Answer with [passage-id] citations")
    found_answer: bool = Field(description="False if the passages do not contain the answer")


class Grounding(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)


class RAGState(TypedDict, total=False):
    question: str
    route: str
    query: str
    candidates: list[Chunk]
    context: list[Chunk]
    rewrites: int
    answer: str
    found_answer: bool
    grounded: bool
    generations: int
    grounding_feedback: str
    trace: Annotated[list[str], operator.add]


def render_passages(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] ({c.heading})\n{c.text}" for c in chunks)


# ---------------------------------------------------------------- graph


def build_graph(
    *,
    retriever: Retriever,
    router: Runnable,
    grader: Runnable,
    rewriter: Runnable,
    generator: Runnable,
    checker: Runnable,
    chat: Runnable,
    k: int = 5,
    max_rewrites: int = 2,
    max_generations: int = 2,
):
    def route(state: RAGState) -> dict:
        decision: Route = router.invoke([SystemMessage(prompts.ROUTER), HumanMessage(state["question"])])
        return {
            "route": decision.action,
            "query": state["question"],
            "rewrites": 0,
            "generations": 0,
            "trace": [f"route: {decision.action}"],
        }

    def after_route(state: RAGState) -> Literal["retrieve", "direct_answer"]:
        return "direct_answer" if state["route"] == "direct" else "retrieve"

    def direct_answer(state: RAGState) -> dict:
        msg = check_refusal(chat.invoke([SystemMessage(prompts.DIRECT), HumanMessage(state["question"])]))
        return {"answer": msg.text, "found_answer": True, "context": [], "trace": ["direct answer"]}

    def retrieve(state: RAGState) -> dict:
        hits = retriever.search(state["query"], k=k)
        return {"candidates": hits, "trace": [f"retrieve '{state['query']}': {len(hits)} hits"]}

    def grade(state: RAGState) -> dict:
        if not state["candidates"]:
            return {"context": [], "trace": ["grade: nothing to grade"]}
        grades: Grades = grader.invoke(
            [
                SystemMessage(prompts.GRADER),
                HumanMessage(f"Question: {state['question']}\n\nPassages:\n{render_passages(state['candidates'])}"),
            ]
        )
        keep = set(grades.relevant_ids)
        context = [c for c in state["candidates"] if c.id in keep]
        return {"context": context, "trace": [f"grade: {len(context)}/{len(state['candidates'])} relevant"]}

    def after_grade(state: RAGState) -> Literal["generate", "rewrite"]:
        if state["context"] or state["rewrites"] >= max_rewrites:
            return "generate"
        return "rewrite"

    def rewrite(state: RAGState) -> dict:
        new: Rewrite = rewriter.invoke(
            [SystemMessage(prompts.REWRITER), HumanMessage(f"Question: {state['question']}\nPrevious query: {state['query']}")]
        )
        return {"query": new.query, "rewrites": state["rewrites"] + 1, "trace": [f"rewrite -> '{new.query}'"]}

    def generate(state: RAGState) -> dict:
        if not state["context"]:
            # Nothing relevant after all rewrites: abstain instead of guessing.
            return {
                "answer": "I couldn't find this in the knowledge base.",
                "found_answer": False,
                "grounded": True,
                "generations": state["generations"] + 1,
                "trace": ["generate: abstained (no relevant context)"],
            }
        prompt = f"Question: {state['question']}\n\nPassages:\n{render_passages(state['context'])}"
        if state.get("grounding_feedback"):
            prompt += f"\n\nYour previous answer contained unsupported claims. Remove or fix them:\n{state['grounding_feedback']}"
        ans: Answer = generator.invoke([SystemMessage(prompts.GENERATOR), HumanMessage(prompt)])
        return {
            "answer": ans.answer,
            "found_answer": ans.found_answer,
            "generations": state["generations"] + 1,
            "trace": [f"generate (attempt {state['generations'] + 1})"],
        }

    def check_grounding(state: RAGState) -> dict:
        if not state["context"] or not state.get("found_answer"):
            return {"grounded": True}
        result: Grounding = checker.invoke(
            [
                SystemMessage(prompts.GROUNDING),
                HumanMessage(f"Passages:\n{render_passages(state['context'])}\n\nAnswer:\n{state['answer']}"),
            ]
        )
        return {
            "grounded": result.grounded,
            "grounding_feedback": "\n".join(f"- {c}" for c in result.unsupported_claims),
            "trace": [f"grounding check: {'ok' if result.grounded else 'unsupported claims found'}"],
        }

    def after_check(state: RAGState) -> Literal["generate", "__end__"]:
        if not state["grounded"] and state["generations"] < max_generations:
            return "generate"
        return END

    g = StateGraph(RAGState)
    for name, fn in [
        ("route", route),
        ("direct_answer", direct_answer),
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("check_grounding", check_grounding),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route)
    g.add_edge("direct_answer", END)
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade)
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check_grounding")
    g.add_conditional_edges("check_grounding", after_check)
    return g.compile()


def default_graph(retriever: Retriever, **kwargs):
    from .llm import get_llm

    fast = get_llm(effort="low", max_tokens=4000)
    return build_graph(
        retriever=retriever,
        router=fast.with_structured_output(Route, method="json_schema"),
        grader=fast.with_structured_output(Grades, method="json_schema"),
        rewriter=fast.with_structured_output(Rewrite, method="json_schema"),
        generator=get_llm(effort="medium").with_structured_output(Answer, method="json_schema"),
        checker=get_llm(effort="medium").with_structured_output(Grounding, method="json_schema"),
        chat=fast,
        **kwargs,
    )
