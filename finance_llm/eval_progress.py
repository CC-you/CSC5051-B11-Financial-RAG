"""Deterministic task-local batches, immutable identity, atomic batch commits."""
import json
from collections import defaultdict
from pathlib import Path

from .common import write_json


def batches(inputs, size):
    groups = defaultdict(list)
    for item in inputs:
        row = item[0]
        groups[(row["dataset"], row.get("answerable", True))].append(item)
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: (len(item[1]), item[0]["id"]))
        for i in range(0, len(group), size):
            yield group[i:i+size]


def generated_span(ids, eos, limit):
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    for i, token in enumerate(ids):
        if token in eos:
            return ids[:i+1], False
    return ids, len(ids) >= limit


class Progress:
    def __init__(self, folder, identity):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        p = self.folder/"identity.json"
        if p.exists():
            if json.loads(p.read_text()) != identity:
                raise ValueError("Incompatible evaluation progress. Use a fresh output directory.")
        elif list(self.folder.glob("batch-*.json")):
            raise ValueError("Missing progress identity")
        else:
            write_json(p, identity)
        self.seconds = 0.

    def read(self, index, ids):
        p = self.folder/f"batch-{index:05d}.json"
        if not p.exists():
            return None
        record = json.loads(p.read_text())
        if [r["id"] for r in record["rows"]] != ids:
            raise ValueError(f"Unexpected IDs in {p}")
        self.seconds += record["seconds"]
        return record["rows"]

    def commit(self, index, rows, seconds):
        write_json(self.folder/f"batch-{index:05d}.json", {"rows": rows, "seconds": seconds})
        self.seconds += seconds
