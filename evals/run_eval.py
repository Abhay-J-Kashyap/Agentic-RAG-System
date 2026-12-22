#!/usr/bin/env python
"""Evaluation harness.

The repository ships ~5,600 question/answer pairs (`ipc_qa.json`,
`crpc_qa.json`, `constitution_qa.json`). This script uses them to produce the
numbers the README claims.

Three modes:

  retrieval  Does the correct source text come back at all? Reports recall@k
             using token overlap between the gold answer and retrieved chunks,
             plus an exact section match where the gold answer names one.
             Cheap, deterministic, no LLM calls beyond embeddings.

  answer     Full pipeline. An LLM judge scores each generated answer against
             the gold answer for correctness and for whether it invented
             anything. Expensive — start with --limit 25.

  guardrail  Runs `answer` twice, with GUARDRAIL_ENABLED on and off, and
             reports the delta. This is the ablation that shows whether the
             guardrail actually earns its latency.

READ THIS BEFORE TRUSTING A NUMBER
----------------------------------
Token overlap is a proxy and it has a large false-positive rate: legal prose
shares heavy boilerplate, so a gold answer often clears the overlap threshold
against an unrelated chunk. Measured on this corpus, ~15-24% of *unanswerable*
questions scored as hits.

So `retrieval` mode computes a NEGATIVE CONTROL automatically: any dataset
whose source document is not in markdown_docs/ has a true recall of 0, and
whatever it scores is the metric's false-positive rate. Always include one
(e.g. constitution_qa.json, when no Constitution is indexed) and compare
`recall_corrected` across runs, never the raw `recall_at_k`.

This matters especially when comparing retrieval modes: BM25 optimises for the
same token overlap the metric measures, so hybrid can inflate the raw score
without retrieving better. `exact_section_recall` has no such bias.

Examples:
    python evals/run_eval.py retrieval --limit 400 --overlap 0.5
    python evals/run_eval.py answer --limit 25 --dataset ipc_qa.json
    python evals/run_eval.py guardrail --limit 25

Results are written to evals/results/<mode>-<timestamp>.json so they can be
pasted into the README with a date attached.
"""

import argparse
import glob
import json
import logging
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "project"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_ROOT / ".env")

logger = logging.getLogger("eval")

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_DATASETS = ["ipc_qa.json", "crpc_qa.json", "constitution_qa.json"]

# Gold answers sometimes name the section they came from ("Section 1 of
# Chapter I"). Where they do, we can check the retrieved chunk's section
# heading directly — an exact match with no false positives, unlike token
# overlap. Only ~12-14% of pairs qualify, so it supplements recall rather than
# replacing it.
_GOLD_SECTION_RE = re.compile(r"[Ss]ection\s+(\d+[A-Za-z]{0,2})")
_CHUNK_SECTION_RE = re.compile(r"##\s*Section\s+(\d+[A-Za-z]{0,2})")

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "be", "for",
    "by", "with", "that", "this", "it", "as", "on", "any", "which", "shall",
    "may", "not", "if", "such", "from", "under", "has", "have", "been", "was",
    "were", "will", "can", "its", "their", "his", "her", "who", "what",
}


def _tokens(text: str) -> set:
    return {
        t for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if t not in _STOPWORDS and len(t) > 2
    }


def load_dataset(names, limit, seed):
    rows = []
    for name in names:
        path = _ROOT / name
        if not path.exists():
            logger.warning("Dataset not found, skipping: %s", path)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data:
            if row.get("question") and row.get("answer"):
                rows.append({**row, "dataset": name})

    if not rows:
        raise SystemExit("No evaluation data found. Expected ipc_qa.json etc. at the repo root.")

    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def _write_results(mode, payload):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS_DIR / f"{mode}-{stamp}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote %s", out)
    return out


# --- Mode: retrieval ---------------------------------------------------------
def eval_retrieval(rows, k, overlap_threshold, search=None):
    """Recall@k through CorpusSearch, the same path the agent's search tool
    uses (score threshold included). Pass `search` to substitute a corpus."""
    import config

    if search is None:
        from db.vector_db_manager import VectorDbManager
        from rag_agent.search import CorpusSearch

        vector_db = VectorDbManager()
        vector_db.assert_mode_matches(config.CHILD_COLLECTION)
        search = CorpusSearch(vector_db.get_collection(config.CHILD_COLLECTION))

    hits, ranks, per_row = 0, [], []
    exact_total = exact_hits = 0

    for i, row in enumerate(rows, 1):
        gold_tokens = _tokens(row["answer"])
        if not gold_tokens:
            continue

        docs = search.search(row["question"], limit=k).hits

        rank = None
        for idx, doc in enumerate(docs):
            overlap = len(gold_tokens & _tokens(doc.page_content)) / len(gold_tokens)
            if overlap >= overlap_threshold:
                rank = idx + 1
                break

        # Exact section match, where the gold answer names one. No false
        # positives: either the retrieved chunk is that section or it is not.
        gold_section = _GOLD_SECTION_RE.search(row["answer"])
        exact_rank = None
        if gold_section:
            exact_total += 1
            wanted = gold_section.group(1).lower()
            for idx, doc in enumerate(docs):
                found = _CHUNK_SECTION_RE.search(doc.page_content)
                if found and found.group(1).lower() == wanted:
                    exact_rank = idx + 1
                    exact_hits += 1
                    break

        if rank:
            hits += 1
            ranks.append(rank)
        per_row.append(
            {
                "question": row["question"],
                "dataset": row["dataset"],
                "rank": rank,
                "exact_rank": exact_rank,
                "has_gold_section": bool(gold_section),
            }
        )

        if i % 25 == 0:
            logger.info("  %s/%s — recall so far %.1f%%", i, len(rows), 100 * hits / i)

    total = len(per_row)

    # Negative control: any dataset whose documents are not in the corpus has a
    # TRUE recall of 0, so whatever it scores is the token-overlap metric's
    # false-positive rate. Without this, a change that merely produces more
    # lexical overlap looks like a retrieval improvement.
    indexed = {
        os.path.splitext(os.path.basename(p))[0].lower()
        for p in glob.glob(os.path.join(config.MARKDOWN_DIR, "*.md"))
    }
    control_hits = control_total = 0
    for r in per_row:
        stem = r["dataset"].replace("_qa.json", "").lower()
        if stem not in indexed:
            control_total += 1
            control_hits += 1 if r["rank"] else 0

    fp_rate = (control_hits / control_total) if control_total else None
    observed = hits / total if total else 0.0

    summary = {
        "mode": "retrieval",
        "n": total,
        "k": k,
        "overlap_threshold": overlap_threshold,
        "retrieval_mode": config.RETRIEVAL_MODE,
        "score_threshold": config.active_score_threshold(),
        f"recall_at_{k}": round(observed, 4),
        "mean_rank_when_found": round(statistics.mean(ranks), 2) if ranks else None,
        "mrr": round(sum(1 / r for r in ranks) / total, 4) if total else 0.0,
        # Exact section match: no false positives, but only defined for the
        # ~12-14% of pairs whose gold answer names a section.
        "exact_section_n": exact_total,
        "exact_section_recall": round(exact_hits / exact_total, 4) if exact_total else None,
    }

    if fp_rate is not None:
        summary["negative_control_n"] = control_total
        summary["false_positive_rate"] = round(fp_rate, 4)
        # observed = true + (1 - true) * fp   =>   true = (observed - fp)/(1 - fp)
        summary["recall_corrected"] = (
            round(max(0.0, (observed - fp_rate) / (1 - fp_rate)), 4) if fp_rate < 1 else None
        )
        logger.warning(
            "Negative control (%s unanswerable questions) scored %.1f%% — that is "
            "the metric's false-positive rate. Compare `recall_corrected`, not "
            "`recall_at_%s`, across runs.",
            control_total, 100 * fp_rate, k,
        )
    else:
        logger.warning(
            "No negative control in this sample. Include a dataset whose "
            "documents are NOT indexed (e.g. --dataset constitution_qa.json) so "
            "the false-positive rate can be measured."
        )

    logger.info("RESULT %s", json.dumps(summary, indent=2))
    return {"summary": summary, "rows": per_row}


# --- Mode: answer ------------------------------------------------------------
JUDGE_PROMPT = """You are grading an AI legal research assistant.

Compare the CANDIDATE answer against the REFERENCE answer for the QUESTION.

Return JSON only, no prose, with exactly these keys:
  "correct": 0-2   (0 = wrong or contradicts the reference,
                    1 = partially correct or incomplete,
                    2 = substantively matches the reference)
  "unsupported": true/false  (true if the candidate asserts a legal rule,
                    section number, penalty or time limit that the reference
                    does not contain)
  "abstained": true/false    (true if the candidate declined to answer, e.g.
                    "I cannot answer this based on the provided documents")
  "note": one short sentence
"""


def _judge(llm, question, reference, candidate):
    from langchain_core.messages import HumanMessage, SystemMessage

    payload = f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nCANDIDATE:\n{candidate}\n"
    resp = llm.invoke([SystemMessage(content=JUDGE_PROMPT), HumanMessage(content=payload)])
    match = re.search(r"\{.*\}", resp.content or "", re.DOTALL)
    if not match:
        return {"correct": 0, "unsupported": False, "abstained": False,
                "note": "unparseable judge output"}
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return {"correct": 0, "unsupported": False, "abstained": False,
                "note": "invalid judge JSON"}


def eval_answers(rows, judge_model):
    import uuid

    import config
    from core.llm_factory import build_chat_model
    from core.rag_system import RAGSystem

    rag = RAGSystem()
    rag.initialize()

    # Record what is actually under test before touching config to build the judge.
    system_provider, system_model = config.LLM_PROVIDER, config.LLM_MODEL

    # The judge uses the same provider unless --judge-model overrides the model.
    # Grading a model with itself inflates scores; prefer a different model, or
    # a different provider where you have quota.
    judge_name = judge_model or system_model
    import importlib

    previous = os.environ.get("LLM_MODEL")
    os.environ["LLM_MODEL"] = judge_name
    importlib.reload(config)
    try:
        judge = build_chat_model(streaming=False, temperature=0)
    finally:
        # Restore, so config never lies about what produced the answers.
        if previous is None:
            os.environ.pop("LLM_MODEL", None)
        else:
            os.environ["LLM_MODEL"] = previous
        importlib.reload(config)

    if judge_name == system_model:
        logger.warning(
            "Judge and system under test are the same model (%s) — "
            "self-grading inflates accuracy. Pass --judge-model to use another.",
            judge_name,
        )

    per_row, latencies = [], []
    for i, row in enumerate(rows, 1):
        started = time.time()
        try:
            # A fresh session per question, through the same turn runner the
            # API and UI use.
            result = rag.ask(row["question"], thread_id=str(uuid.uuid4()))
            answer = result.answer
            guardrail_reports = result.guardrail
        except Exception as exc:
            logger.warning("Query failed: %s", exc)
            per_row.append({"question": row["question"], "error": str(exc)})
            continue

        elapsed = time.time() - started
        latencies.append(elapsed)
        grade = _judge(judge, row["question"], row["answer"], answer)
        per_row.append(
            {
                "question": row["question"],
                "dataset": row["dataset"],
                "answer": answer,
                "latency_s": round(elapsed, 2),
                "guardrail": guardrail_reports,
                **grade,
            }
        )
        logger.info(
            "  %s/%s correct=%s unsupported=%s (%.1fs)",
            i, len(rows), grade.get("correct"), grade.get("unsupported"), elapsed,
        )

    graded = [r for r in per_row if "correct" in r]
    n = len(graded) or 1
    summary = {
        "mode": "answer",
        "n": len(graded),
        "failed_queries": len(per_row) - len(graded),
        "provider": system_provider,
        "model": system_model,
        "judge_model": judge_name,
        "self_graded": judge_name == system_model,
        "retrieval_mode": config.RETRIEVAL_MODE,
        "guardrail_enabled": config.GUARDRAIL_ENABLED,
        "accuracy_full_credit": round(sum(1 for r in graded if r.get("correct") == 2) / n, 4),
        "accuracy_partial_credit": round(sum(r.get("correct", 0) for r in graded) / (2 * n), 4),
        "unsupported_claim_rate": round(sum(1 for r in graded if r.get("unsupported")) / n, 4),
        "abstention_rate": round(sum(1 for r in graded if r.get("abstained")) / n, 4),
        "median_latency_s": round(statistics.median(latencies), 2) if latencies else None,
    }
    logger.info("RESULT %s", json.dumps(summary, indent=2))
    return {"summary": summary, "rows": per_row}


# --- Mode: guardrail ablation ------------------------------------------------
def eval_guardrail(rows, judge_model):
    import importlib

    import config

    results = {}
    for enabled in (False, True):
        os.environ["GUARDRAIL_ENABLED"] = "true" if enabled else "false"
        importlib.reload(config)
        logger.info("=== Running with guardrail %s ===", "ON" if enabled else "OFF")
        results["on" if enabled else "off"] = eval_answers(rows, judge_model)

    off, on = results["off"]["summary"], results["on"]["summary"]
    delta = {
        "mode": "guardrail_ablation",
        "n": on["n"],
        "unsupported_claim_rate_off": off["unsupported_claim_rate"],
        "unsupported_claim_rate_on": on["unsupported_claim_rate"],
        "unsupported_claim_rate_delta": round(
            on["unsupported_claim_rate"] - off["unsupported_claim_rate"], 4
        ),
        "accuracy_off": off["accuracy_full_credit"],
        "accuracy_on": on["accuracy_full_credit"],
        "abstention_rate_off": off["abstention_rate"],
        "abstention_rate_on": on["abstention_rate"],
        "median_latency_off_s": off["median_latency_s"],
        "median_latency_on_s": on["median_latency_s"],
    }
    logger.info("RESULT %s", json.dumps(delta, indent=2))
    return {"summary": delta, "detail": results}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["retrieval", "answer", "guardrail"])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13, help="Fixed so runs are comparable")
    parser.add_argument("--dataset", action="append", help="Repeatable; defaults to all three")
    parser.add_argument("--k", type=int, default=5, help="retrieval mode: top-k")
    parser.add_argument(
        "--overlap", type=float, default=0.5,
        help="retrieval mode: token-overlap hit threshold. Raise it until the "
             "negative control approaches zero.",
    )
    parser.add_argument(
        "--judge-model", default=None,
        help="Model name for the LLM judge. Defaults to LLM_MODEL. Using a "
             "different model than the one under test gives less biased grades.",
    )
    args = parser.parse_args()

    from utils import configure_logging

    configure_logging()

    rows = load_dataset(args.dataset or DEFAULT_DATASETS, args.limit, args.seed)
    logger.info("Evaluating %s question(s), mode=%s, seed=%s", len(rows), args.mode, args.seed)

    if args.mode == "retrieval":
        payload = eval_retrieval(rows, args.k, args.overlap)
    elif args.mode == "answer":
        payload = eval_answers(rows, args.judge_model)
    else:
        payload = eval_guardrail(rows, args.judge_model)

    payload["run"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "limit": args.limit,
        "seed": args.seed,
        "datasets": args.dataset or DEFAULT_DATASETS,
    }
    _write_results(args.mode, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())