"""Document-scoped BM25. No question/answer/evidence annotation in the index."""
from __future__ import annotations
import math
import re
from collections import Counter, defaultdict
from .common import iter_jsonl

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25:
    def __init__(self, rows):
        self.rows = list(rows)
        self.counts = [Counter(words(x["text"])) for x in self.rows]
        self.lengths = [sum(v.values()) for v in self.counts]
        self.avg = sum(self.lengths) / max(len(self.lengths), 1) or 1
        self.df = Counter(t for counts in self.counts for t in counts)
    def search(self, query, k=4):
        q = set(words(query))
        scores = []
        for i, counts in enumerate(self.counts):
            score = 0.
            for term in q & counts.keys():
                tf = counts[term]
                idf = math.log(1 + (len(self.rows)-self.df[term]+.5)/(self.df[term]+.5))
                score += idf * tf * 2.2 / (tf+1.2*(.25+.75*self.lengths[i]/self.avg))
            scores.append((score, i))
        return [self.rows[i] for _, i in sorted(scores,key=lambda x:(-x[0],x[1]))[:k]]

def company_key(doc):
    # TAT-QA anonymizes the company, its document is the narrowest defensible scope.
    if doc.startswith("finqa:"):
        return doc.split("/",1)[0]
    if doc.startswith("financebench:"):
        return re.split(r"_\d{4}(?:_|$)",doc,maxsplit=1)[0]
    return doc

class Retrieval:
    def __init__(self, path, document_ids, scope="document"):
        if scope not in {"document","company"}:
            raise ValueError("Expected document or company retrieval scope")
        self.key = company_key if scope=="company" else str
        wanted = {self.key(d) for d in document_ids}
        grouped = defaultdict(list)
        for row in iter_jsonl(path):
            key=self.key(row["document_id"])
            if key in wanted:
                grouped[key].append(row)
        missing=wanted-grouped.keys()
        if missing:
            raise ValueError(f"Missing retrieval pools: {sorted(missing)[:10]}")
        self.index={k:BM25(v) for k,v in grouped.items()}

    def search(self, document_id, query, k=4):
        return self.index[self.key(document_id)].search(query,k)
