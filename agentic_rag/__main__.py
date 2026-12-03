"""CLI.

  python -m agentic_rag ask "How many PTO days do I get?"
  python -m agentic_rag chat
  python -m agentic_rag eval --retrieval-only      # offline, no API key
  python -m agentic_rag eval                       # full agent eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from .evaluate import load_cases, retrieval_recall, run_end_to_end
from .retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent
console = Console()


def show_result(result: dict, verbose: bool) -> None:
    if verbose:
        for step in result.get("trace", []):
            console.print(f"[dim]  > {step}[/]")
    console.print(f"\n{result['answer']}\n")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Self-correcting agentic RAG over your documents")
    parser.add_argument("--docs", type=Path, default=ROOT / "data" / "docs", help="Folder of .md/.txt/.pdf files")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("-v", "--verbose", action="store_true", help="Show the agent's decision trace")
    chat = sub.add_parser("chat")
    chat.add_argument("-v", "--verbose", action="store_true")
    ev = sub.add_parser("eval")
    ev.add_argument("--cases", type=Path, default=ROOT / "data" / "eval.jsonl")
    ev.add_argument("--retrieval-only", action="store_true", help="Only score retrieval (no API calls)")
    ev.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    retriever = BM25Retriever.from_dir(args.docs)
    console.print(f"[dim]Indexed {len(retriever.chunks)} chunks from {args.docs}[/]")

    if args.cmd == "eval":
        cases = load_cases(args.cases)
        recall, rows = retrieval_recall(retriever, cases, k=args.k)
        t = Table(title=f"Retrieval recall@{args.k}: {recall:.0%}")
        t.add_column("Question")
        t.add_column("Hit")
        for q, ok in rows:
            t.add_row(q, "[green]yes[/]" if ok else "[red]no[/]")
        console.print(t)
        if args.retrieval_only:
            return 0

    from .graph import default_graph

    graph = default_graph(retriever)

    if args.cmd == "ask":
        show_result(graph.invoke({"question": args.question}), args.verbose)
    elif args.cmd == "chat":
        console.print("Ask about the documents. Ctrl+C or 'exit' to quit.")
        while True:
            try:
                q = console.input("[bold]You:[/] ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                show_result(graph.invoke({"question": q}), args.verbose)
    else:
        rows = run_end_to_end(graph, cases)
        t = Table(title="End-to-end eval")
        for col in ["Question", "Correct", "Citations valid", "Steps", "Seconds"]:
            t.add_column(col)
        for r in rows:
            t.add_row(r["question"], _yn(r["correct"]), _yn(r["citations_valid"] and r["cited"]), str(r["steps"]), str(r["seconds"]))
        console.print(t)
        n = len(rows)
        console.print(
            f"Accuracy: {sum(r['correct'] for r in rows) / n:.0%}   "
            f"Citation validity: {sum(r['citations_valid'] and r['cited'] for r in rows) / n:.0%}"
        )
    return 0


def _yn(ok: bool) -> str:
    return "[green]yes[/]" if ok else "[red]no[/]"


if __name__ == "__main__":
    sys.exit(main())
