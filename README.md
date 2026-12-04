# Agentic RAG: Self-Correcting Retrieval with Evals

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C) ![Claude](https://img.shields.io/badge/LLM-Claude-D97757) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A question-answering agent over your own documents that **decides** how to answer instead of always running "retrieve top-k, then generate". It routes questions, grades what it retrieves, rewrites failed searches, checks its own answers for hallucinations, and **says "I don't know"** when the documents don't contain the answer. It comes with an **evaluation harness**, because a RAG system you haven't measured is a RAG system you can't improve.

Ships with a small fictional company knowledge base (HR handbook, product specs, incident runbook, API docs). Point `--docs` at your own folder of `.md`, `.txt` or `.pdf` files.

Example output:

```text
$ python -m agentic_rag ask "How long does it take to charge the Atlas to 80%?" -v
  > route: retrieve
  > retrieve 'How long does it take to charge the Atlas to 80%?': 5 hits
  > grade: 1/5 relevant
  > generate (attempt 1)
  > grounding check: ok

The Atlas charges from 0 to 80% in 45 minutes using the NW-DOCK fast charger [product-specs.md#0].
```

## Architecture

```mermaid
flowchart TD
    Q([question]) --> RT{route}
    RT -->|small talk| D[direct answer] --> E([END])
    RT -->|needs docs| RE[retrieve<br/><i>BM25</i>]
    RE --> G{grade passages}
    G -->|none relevant| RW[rewrite query] --> RE
    G -->|relevant / max rewrites| GEN[generate<br/><i>cited answer or abstain</i>]
    GEN --> HC{grounding check}
    HC -->|unsupported claims| GEN
    HC -->|grounded| E
```

| Agentic behaviour | Why it matters |
|---|---|
| **Routing** | Skips retrieval for greetings and small talk, saving cost and avoiding irrelevant context |
| **Relevance grading** | Drops off-topic passages before generation, which reduces distraction and hallucination |
| **Query rewriting** | Recovers when the user's wording doesn't match the documents' vocabulary |
| **Grounding check** | A second model call verifies every claim against the passages and regenerates if needed |
| **Abstention** | Answers "not in the knowledge base" instead of making something up |
| **Citations** | Every sentence cites a passage id; the eval checks that cited ids were actually retrieved |

## Evaluation

```bash
python -m agentic_rag eval --retrieval-only   # offline, no API key: recall@k
python -m agentic_rag eval                    # full agent: accuracy, abstention, citation validity
```

`data/eval.jsonl` is a golden set of questions with expected sources and facts, including an **unanswerable** question that the agent must decline. Metrics:

- **Retrieval recall@5**: is the right document in the top 5? (Currently 100% on the sample set, and enforced in CI.)
- **Answer accuracy**: does the answer contain the expected facts, or abstain correctly?
- **Citation validity**: do all cited ids exist among the retrieved passages?

## Quickstart

```bash
git clone <this-repo> && cd agentic-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # add your ANTHROPIC_API_KEY

python -m agentic_rag ask "What is the API rate limit?" -v
python -m agentic_rag chat
python -m agentic_rag --docs ~/my-notes chat     # your own documents
```

## Design decisions

- **BM25 retrieval** keeps the project dependency-light and fully local. The `Retriever` protocol in `retriever.py` is the seam for adding a vector store or a hybrid (BM25 + embeddings) retriever.
- **Section-aware chunking**: chunks follow Markdown headings and keep their heading, so each passage makes sense on its own.
- **Cheap models for cheap decisions**: routing, grading and rewriting run at `low` effort; generation and fact-checking run at `medium`.
- **Bounded loops**: at most 2 rewrites and 2 generations per question, so cost and latency stay bounded.

## Project structure

```
agentic_rag/
  graph.py       # the agent: state, nodes, routing
  retriever.py   # loading, chunking, BM25
  evaluate.py    # recall@k, accuracy, citation validity
  prompts.py
data/
  docs/          # sample knowledge base
  eval.jsonl     # golden evaluation set
tests/           # offline tests (fake LLMs + real retrieval)
```

## Ideas to extend

- Hybrid retrieval with embeddings + reciprocal rank fusion, and compare it to BM25 using the eval
- An LLM-as-judge metric for answer quality beyond keyword matching
- Multi-hop questions that need the agent to retrieve several times

## License

MIT
