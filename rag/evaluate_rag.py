"""Compare RAG and LLM-only answers and chart completed human ratings."""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR, OUTPUT_DIR, configure_logging
from llm.client import GroqClient
from llm.prompts import LLM_ONLY_SYSTEM
from rag.assistant import ask

LOGGER = logging.getLogger(__name__)
RATINGS = ["manual_correctness", "manual_faithfulness"]


def evaluate_questions(out: Path = OUTPUT_DIR, k: int = 3) -> pd.DataFrame:
    """Time each branch and compare retrieved filenames with reference sources."""
    questions = json.loads((DATA_DIR / "eval_questions.json").read_text())
    baseline = GroqClient(component="llm_only")
    grounded = GroqClient(component="rag_evaluation")
    rows = []
    for item in questions:
        question = item["question"]
        for method in ("LLM-only", "RAG"):
            start = perf_counter()
            if method == "RAG":
                result = ask(question, k=k, client=grounded)
                answer, citations = result["answer"], result["citations"]
                sources = [ctx["source"] for ctx in result["contexts"]]
                hit = int(item["expected_source"] in sources)
            else:
                answer = baseline.generate(LLM_ONLY_SYSTEM, question, temperature=0, top_p=.95,
                                           max_output_tokens=512)
                sources, citations, hit = [], [], None
            rows.append({**item, "method": method, "mode": baseline.mode, "model": baseline.model,
                         "k": k, "answer": answer, "citations": json.dumps(citations),
                         "retrieved_sources": json.dumps(sources), "retrieval_hit": hit,
                         "latency_ms": (perf_counter() - start) * 1000,
                         **dict.fromkeys(RATINGS, "")})
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "rag_evaluation.csv"
    if destination.exists():
        prior = pd.read_csv(destination)
        if any(column in prior and prior[column].notna().any() for column in RATINGS):
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            destination.rename(out / f"rag_evaluation_rated_{suffix}.csv")
    df.to_csv(destination, index=False)
    LOGGER.info("%s | Retrieval hit-rate@%d = %.1f%% on %d questions",
                baseline.mode, k, df.loc[df.method == "RAG", "retrieval_hit"].mean()*100, len(questions))
    return df


def plot_ratings(path: Path, out: Path = OUTPUT_DIR) -> Path:
    """Chart paired 1–5 human ratings once both methods have a rating for each question."""
    data = pd.read_csv(path)
    for column in RATINGS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not data[column].isin(range(1, 6)).all():
            raise ValueError(f"Fill every {column} cell with an integer from 1 to 5")
    if data.empty or data.duplicated(["question", "method"]).any() or not all(
        set(group.method) == {"LLM-only", "RAG"} for _, group in data.groupby("question")
    ):
        raise ValueError("Each question must have one rating for each method")
    averages = data.groupby("method")[RATINGS].mean().rename(columns={
        "manual_correctness": "Correctness", "manual_faithfulness": "Faithfulness"})
    ax = averages.plot.bar(rot=0, color=["#17645d", "#4285ae"], ylim=(0, 5.3),
                           ylabel="Mean human rating (1–5)", xlabel="")
    ax.set_title(f"Human review of {', '.join(data['mode'].unique())} answers")
    ax.figure.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "rag_manual_ratings.png"
    ax.figure.savefig(destination, dpi=150)
    plt.close(ax.figure)
    return destination


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, help="Chart a completed evaluation CSV")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.ratings:
        try:
            LOGGER.info("Saved %s", plot_ratings(args.ratings))
        except ValueError as exc:
            parser.error(str(exc))
    else:
        evaluate_questions(k=args.k)
