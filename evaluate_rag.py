"""Reproduce the B16 retrieval and optional local Qwen evaluation. No hosted API."""

import argparse
import csv
from datetime import datetime
import json
import re
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

from rag import Engine, ROOT, METHODS, normalize
from rag_chat import answer_question, citation_ids, supported


def cases(split):
    with (ROOT / "knowledge/questions.psv").open(encoding="utf8") as f:
        return [d for d in csv.DictReader(f, delimiter="|") if d["split"] == split]


def retrieval_metrics(rows):
    positive = [r for r in rows if r["gold"]]
    negatives = [r for r in rows if not r["gold"]]
    hits = [[i for i, k in enumerate(r["ids"], 1) if k in r["gold"]] for r in positive]
    return dict(
        recall5=mean(len(h) / len(r["gold"]) for h, r in zip(hits, positive)),
        precision5=mean(len(h) / 5 for h in hits),
        recall3=mean(sum(i <= 3 for i in h) / len(r["gold"]) for h, r in zip(hits, positive)),
        mrr5=mean(1 / h[0] if h else 0 for h in hits),
        refused=sum(bool(r["denial"]) for r in negatives),
        over_refused=sum(bool(r["denial"]) for r in positive),
        cache_hits=sum(r["cache"] == "命中" for r in rows),
        median_ms=median(r["ms"] for r in rows),
        mean_ms=mean(r["ms"] for r in rows),
    )


def grade(answer, row):
    content, docs = answer["content"], answer["sources"]
    cites = citation_ids(content, docs)
    facts = row["facts"].split(";")
    body = normalize(re.sub(r"\[\d+\]", "", content))

    def contains(fact):
        if re.fullmatch(r"\d+(?:\.\d+)?", fact):
            return bool(re.search(r"(?<![a-z0-9.])" + re.escape(fact) + r"(?![0-9.])", body))
        return normalize(fact) in body

    return dict(
        text=content,
        route=answer["route"],
        cited=sorted(cites),
        facts_present=all(contains(x) for x in facts) if row["facts"] else None,
        cites_gold=set(row["gold"]) <= cites if row["gold"] else None,
        citation_and_number_check=supported(content, docs),
        refused=answer["refused"],
    )


def run(split, generate, guarded_only=False):
    engine = Engine()
    if not engine.ready():
        raise RuntimeError("请先准备 BGE 与 FAISS")
    questions = cases(split)
    engine.fingerprint += ":eval-" + uuid4().hex
    out = ROOT / "outputs/B16" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    engine.search("什么是 Dice", "rerank")
    all_rows = {}
    for method in METHODS:
        rows = []
        for item in questions:
            q = item["question"]
            gold = item["evidence"].split(";") if item["evidence"] else []
            assert all(k in engine.docs for k in gold)
            if method == "cached":
                engine.search(q, method)
            rows.append(dict(**item, gold=gold, **engine.search(q, method)))
        all_rows[method] = rows
    report = {m: retrieval_metrics(rows) for m, rows in all_rows.items()}
    report["cache_agreement"] = sum(
        (a["ids"], a["denial"]) == (b["ids"], b["denial"])
        for a, b in zip(all_rows["guarded"], all_rows["cached"])
    )
    (out / "retrieval.json").write_text(
        json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not (generate or guarded_only):
        return
    from llm_client import DEFAULT_LOCAL_BASE_URL, DEFAULT_LOCAL_MODEL

    settings = dict(provider="local", base_url=DEFAULT_LOCAL_BASE_URL, model=DEFAULT_LOCAL_MODEL)
    # Cache changes retrieval only. R6 is checked above against R5, not counted twice.
    generation_methods = ("guarded",) if guarded_only else ("plain", *METHODS[:-1])
    records = []
    with (out / "answers.jsonl").open("w", encoding="utf8") as f:
        for i, item in enumerate(questions):
            if item["generate"] != "yes":
                continue
            for method in generation_methods:
                row = all_rows.get(method, all_rows["bm25"])[i]
                start = perf_counter()
                result = answer_question(item["question"], method, settings, engine, row)
                record = dict(
                    method=method,
                    question=item["question"],
                    seconds=perf_counter() - start,
                    **grade(result, row)
                )
                records.append(record)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
            print(i + 1, item["question"], record["route"], flush=True)

    grade_summary = {}
    for method in generation_methods:
        valid = [r for r in records if r["method"] == method and r["facts_present"] is not None]
        unknown = [r for r in records if r["method"] == method and r["facts_present"] is None]
        grade_summary[method] = {
            "answerable": len(valid),
            "unanswerable": len(unknown),
            "contains_all_facts": sum(r["facts_present"] for r in valid),
            "cites_all_sources": sum(r["cited"] != [] and r["cites_gold"] for r in valid),
            "refused_unknown": sum(r["refused"] for r in unknown),
        }
    (out / "grading.json").write_text(json.dumps(grade_summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test", "extra"), default="dev")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument(
        "--guarded-only",
        action="store_true",
        help="Run only the production answer policy for marked questions",
    )
    args = parser.parse_args()
    run(args.split, args.generate, args.guarded_only)
