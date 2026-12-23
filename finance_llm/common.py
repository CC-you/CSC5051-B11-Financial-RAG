"""Shared I/O, paths, prompts and deterministic row selection."""
from __future__ import annotations
import hashlib
import json
import random
import re
from pathlib import Path
from .answers import format_answer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "experiment"
FINAL = "Final answer:"
REFUSAL = "INSUFFICIENT_EVIDENCE"
SYSTEM = ("You are a careful financial analyst. Use the supplied evidence when available. "
          "Do not invent facts or numbers. Show concise reasoning, then finish with exactly one "
          "line beginning 'Final answer:'. Put only the scalar and unit, option letter, list, or concise answer on that line. If the question cannot be answered from the available "
          "information, write 'Final answer: INSUFFICIENT_EVIDENCE'.")
GENERAL_SYSTEM = ("Solve the question. Reason briefly, then finish with exactly one line "
                  "beginning 'Final answer:' containing only the numeric answer or option letter.")

def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

def uid(*args):
    return hashlib.sha256("\x1f".join(norm(x) for x in args).encode()).hexdigest()[:24]

def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def sample(rows, n, seed):
    return random.Random(seed).sample(list(rows), min(n, len(rows)))

def finance_messages(row, context=None, with_answer=False, include_unit_hint=False):
    question = row["question"]
    doc = row.get("document_id", "")
    label = row.get("document_label", doc)
    if include_unit_hint and row.get("unit"):
        question += f" (Report the final answer in {row['unit']} if applicable.)"
    evidence = "\n\nUse only the supplied excerpt as evidence:\n" + context if context is not None else "\n\nNo source passage was supplied."
    user = "Source document: " + label + evidence + "\n\nQuestion: " + question
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if with_answer:
        reasoning = str(row.get("reasoning") or "").strip()
        answer = format_answer(row["answer"], row.get("unit", ""))
        messages.append({"role": "assistant", "content": (reasoning + "\n" if reasoning else "") + FINAL + " " + answer})
    return messages

def general_messages(row):
    question = row["question"]
    if row["dataset"] == "MMLU":
        options = row["evidence"]["choices"]
        question += "\n" + "\n".join(f"{key}. {v}" for key, v in zip("ABCD", options))
        question += "\nReturn the letter of the correct choice."
    return [{"role":"system","content":GENERAL_SYSTEM},{"role":"user","content":question}]


def training_messages(row, with_answer=False, include_unit_hint=False):
    if row.get("dataset") == "GSM8K":
        messages = general_messages(row)
        if with_answer:
            messages.append({"role": "assistant", "content": row["reasoning"] + "\n" + FINAL + " " + format_answer(row["answer"])})
        return messages
    return finance_messages(row, row["context"], with_answer, include_unit_hint)
