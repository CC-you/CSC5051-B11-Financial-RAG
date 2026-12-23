"""Deterministic v3 training mix. Inputs are upstream training partitions only."""
import json
import random
import re
from collections import Counter, defaultdict

from .answers import parse_scalar
from .common import REFUSAL, norm, read_jsonl, training_messages, uid


def scalar(row):
    value = row["answer"]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return parse_scalar(value)


def middle_difficulty(row):
    # Annotation-only proxy, independent of any held-out predictions.
    return 1 <= len(re.findall(r"\b(?:add|divide|multiply|subtract)\(|(?<=\d)\s*[-+*/]", str(row["reasoning"]))) <= 3


def grpo_partition(rows, rng):
    docs = defaultdict(list)
    for row in rows:
        if scalar(row) is not None:
            docs[row["document_id"]].append(row)
    names = list(docs)
    rng.shuffle(names)
    # Preserve enough FinQA documents for supervision while sampling both tasks.
    selected = []
    for dataset, quota in (("FinQA", 300), ("TAT-QA", 1700)):
        bank = []
        for name in names:
            group = docs[name]
            if group[0]["dataset"] == dataset:
                bank.extend(group)
                if len(bank) >= quota * 1.20:
                    break
        rng.shuffle(bank)
        bank.sort(key=lambda r: not middle_difficulty(r))
        selected.extend(bank[:quota])
    if len(selected) != 2000:
        raise ValueError("Insufficient eligible numeric training documents")
    return selected


def abstentions(pool, forbidden, rng, target=750, id_prefix="v3-abstain", forbidden_contexts=()):
    # Two constructions. The second retains the natural question and supplies a
    # verbatim, non-quantitative financial disclosure from the same document.
    output = []
    used = set(forbidden)
    blocked_ctx = set(forbidden_contexts)
    counts = Counter()
    half = target // 2
    other = target - half
    money = re.compile(r"\b(?:revenue|income|expense|sales|cash|debt|assets?|liabilities|profit|costs?)\b", re.I)
    quantity = re.compile(r"\d|\b(?:no|none|nil|zero|one|two|three|four|five|six|seven|eight|nine|ten|half|double|hundred|thousand|million|billion)\b", re.I)
    for row in rng.sample(pool, len(pool)):
        question = row["question"]
        if not scalar(row) or not money.search(question):
            continue
        if re.search(r"\b(?:if|assuming|hypothetically|count|number of|how many)\b",question,re.I):
            continue
        if re.search(r"\d", re.sub(r"\b(?:19|20)\d{2}\b","",question)):
            continue
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
        context = row["context"]
        if len(years) == 1 and counts["absent_period"] < half:
            year = str(rng.randrange(2031, 2051))
            if year in context or year in row["document_label"]:
                continue
            question = question.replace(next(iter(years)), year)
            kind = "absent_period"
            proof = {"absent_year": year}
        elif counts["withheld_figures"] < other:
            if not re.search(r"\b(?:how much|what (?:was|were|is|are)|amount of)\b", question, re.I):
                continue
            if re.search(r"\b(?:percent|change|ratio|difference|average|growth|how many|why|which)\b", question, re.I):
                continue
            lines = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", context)
                     if 45 <= len(s.strip()) <= 350 and "|" not in s and not quantity.search(s)
                     and uid(s.strip()) not in blocked_ctx]
            if not lines:
                continue
            context = rng.choice(lines)
            kind = "withheld_figures"
            proof = {"scope": "single non-quantitative source sentence"}
        else:
            continue
        if norm(question) in used:
            continue
        used.add(norm(question))
        counts[kind] += 1
        output.append({**row, "id": uid(id_prefix, row["id"], kind), "question": question,
                       "context": context, "answer": REFUSAL, "unit": "", "reasoning": "",
                       "answerable": False, "recipe": "refusal", "construction": kind,
                       "numeric_reference": None, "evidence": {"parent_id": row["id"], **proof}})
        if len(output) == target:
            return output
    raise ValueError(f"Insufficient controlled training rows: {counts}")


def grpo_with_abstentions(grpo_rows, forbidden, seed, total=2000, refusal_count=200, forbidden_contexts=()):
    """Build the 90% answerable + 10% unanswerable GRPO pool strictly inside the GRPO partition."""
    base = sorted(grpo_rows, key=lambda r: r["id"])
    rng = random.Random(seed)
    refusals = abstentions(base, forbidden, rng, target=refusal_count, id_prefix="v3-grpo-abstain",
                           forbidden_contexts=forbidden_contexts)
    refusal_questions = {norm(r["question"]) for r in refusals}
    # Remove any positive sample whose question stem collides with a withheld_figures refusal.
    answerable_pool = [r for r in base if norm(r["question"]) not in refusal_questions]
    ans_target = total - refusal_count
    finqa_pool = [r for r in answerable_pool if r["dataset"] == "FinQA"]
    tat_pool = [r for r in answerable_pool if r["dataset"] == "TAT-QA"]
    finqa_quota = min(len(finqa_pool), round(ans_target * 300 / 2000))
    tat_quota = ans_target - finqa_quota
    if len(tat_pool) < tat_quota:
        raise ValueError(f"Insufficient answerable GRPO rows: FinQA={len(finqa_pool)}, TAT-QA={len(tat_pool)}")
    rng.shuffle(finqa_pool)
    finqa_pool.sort(key=lambda r: not middle_difficulty(r))
    rng.shuffle(tat_pool)
    tat_pool.sort(key=lambda r: not middle_difficulty(r))
    chosen_ans = finqa_pool[:finqa_quota] + tat_pool[:tat_quota]
    formatted = []
    for r in chosen_ans:
        item = {**r, "answerable": True, "recipe": r["dataset"]}
        item["prompt"] = training_messages(item)
        item["ground_truth"] = json.dumps(item["answer"], ensure_ascii=False)
        item["moderate_proxy"] = middle_difficulty(item)
        formatted.append(item)
    for r in refusals:
        item = {**r, "answerable": False, "recipe": "refusal", "moderate_proxy": False}
        item["prompt"] = training_messages(item)
        item["ground_truth"] = json.dumps(item["answer"], ensure_ascii=False)
        formatted.append(item)
    rng.shuffle(formatted)
    if len(formatted) != total:
        raise ValueError(f"GRPO quota missed: {len(formatted)}/{total}")
    return formatted


def training_mix(rows, raw, heldout, seed):
    rng = random.Random(seed)
    grpo = grpo_partition(rows, rng)
    reserved_docs = {r["document_id"] for r in grpo}
    reserved_text = {uid(r["context"]) for r in grpo}
    reserved_questions = {norm(r["question"]) for r in grpo}
    available = [r for r in rows if r["document_id"] not in reserved_docs and
                 uid(r["context"]) not in reserved_text and norm(r["question"]) not in reserved_questions]
    rng.shuffle(available)
    blocked = {norm(r["question"]) for r in heldout + grpo}
    refusal = abstentions(available, blocked, rng)
    refusal_questions = {norm(r["question"]) for r in refusal}
    available = [r for r in available if norm(r["question"]) not in refusal_questions]
    finqa = [r for r in available if r["dataset"] == "FinQA"][:2500]
    tat = [r for r in available if r["dataset"] == "TAT-QA"]
    # Prefer annotated evidence for explanatory/text questions. Only quote
    # sentences that occur in the supplied context and support an answer span.
    explanations = []
    for row in tat:
        gold = row["answer"]
        if not isinstance(gold, list) or not any(len(str(v).split()) >= 4 for v in gold):
            continue
        citations = [p for p in row["evidence"]["paragraphs"] if p in row["context"] and
                     any(norm(v) in norm(p) for v in gold) and len(p.split()) <= 120]
        if citations:
            explanations.append({**row, "recipe": "evidence_text", "reasoning": 'The report states: "' + citations[0] + '"'})
    explanations = explanations[:1200]
    taken = {r["id"] for r in explanations}
    answerable = finqa + explanations + [r for r in tat if r["id"] not in taken][:8500-len(finqa)-len(explanations)]
    blocked.update(norm(r["question"]) for r in answerable)
    official_test = read_jsonl(raw/"gsm8k/grade_school_math/data/test.jsonl")
    blocked.update(norm(r["question"]) for r in official_test + refusal)
    general = []
    train_path = "gsm8k/grade_school_math/data/train.jsonl"
    upstream = read_jsonl(raw/train_path)
    for r in rng.sample(upstream, len(upstream)):
        q = r["question"]
        if norm(q) in blocked:
            continue
        rationale, answer = r["answer"].rsplit("####", 1)
        key = uid("gsm8k-train", q)
        general.append(dict(id=key, document_id=key, group=key, dataset="GSM8K", split="train",
                            source=train_path, question=q, context="", answer=answer.strip(), unit="",
                            reasoning=rationale.strip(), recipe="general_cot"))
        blocked.add(norm(q))
        if len(general) == 750:
            break
    sft = [{**r, "recipe": r.get("recipe", r["dataset"])} for r in answerable + refusal + general]
    rng.shuffle(sft)
    rng.shuffle(grpo)
    if len(sft) != 10000:
        raise ValueError(f"SFT quota missed: {len(sft)}")
    grpo_blocked = {norm(r["question"]) for r in heldout + sft}
    grpo_blocked_ctx = {uid(r["context"]) for r in heldout + sft if "context" in r}
    grpo_mixed = grpo_with_abstentions(grpo, grpo_blocked, seed, forbidden_contexts=grpo_blocked_ctx)
    return ([{**r, "messages": training_messages(r, True)} for r in sft], grpo_mixed)
