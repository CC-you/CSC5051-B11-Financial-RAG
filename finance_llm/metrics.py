"""Conservative, deterministic answer and refusal scoring. No external judge."""
from __future__ import annotations
import json
import re
from collections import Counter
from functools import lru_cache

from .common import DATA, REFUSAL, norm, read_jsonl
from .answers import SCORER_VERSION, numeric, parse_scalar, scalar_match, SCALES, CURRENCIES, _requested

def final_answer(text):
    matches = re.findall(r"(?im)^\s*(?:\*\*)?final answer[ \t]*:[ \t]*(?:\*\*)?([^\n]+)", text)
    if not matches:
        return None
    # Strip markdown delimiters, but retain unpaired currency "$".
    ans=matches[-1].strip().strip(" *\x60").strip()
    if len(ans)>2 and ans.startswith("$") and ans.endswith("$"):
        ans=ans[1:-1].strip()
    return ans

def is_refusal(text):
    ans = final_answer(text)
    last = text.strip().splitlines()[-1] if text.strip() else ""
    return bool(ans and final_answer(last) and norm(ans).strip(" .!?") == REFUSAL.casefold())

def tokens(s):
    text=norm(s).replace("−","-")
    # Preserve accounting negatives inside prose; do not make -426 and 426
    # textually identical just because the scalar is part of a longer answer.
    def accounting(m):
        val=parse_scalar(m.group())
        if val is None:return m.group()
        return f" {val.value:g} {val.unit} "
    text=re.sub(r"\([^()]+\)",accounting,text)
    text=re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))","",text)
    return re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|[a-z]+",text)

def token_f1(pred,gold):
    a,b=Counter(tokens(pred)),Counter(tokens(gold))
    common=sum((a&b).values())
    if not (a and b):
        return float(norm(pred)==norm(gold))
    return 2*common/(sum(a.values())+sum(b.values()))

def _text_exact(pred,gold):
    a,b=tokens(pred),tokens(gold)
    return a==b if a and b else norm(pred)==norm(gold)

def _list_values(pred):
    if pred.startswith("[") and pred.endswith("]"):
        try:
            items=json.loads(pred)
            if isinstance(items,list) and all(not isinstance(x,(dict,list)) for x in items):
                return [str(x) for x in items]
        except (TypeError,ValueError):
            pass
    return re.split(r"\s*;\s*",pred)

def _item_match(pred,gold,unit,discrete=False):
    if parse_scalar(gold) is not None:
        return scalar_match(pred,gold,unit,discrete=discrete)
    if parse_scalar(pred) is not None:
        return False
    return norm(pred).strip(" .")==norm(gold).strip(" .")

def _multispan(pred,gold,unit,discrete=False):
    """Order-independent, multiplicity-aware item F1. Numeric items use the scalar verifier."""
    vals=_list_values(pred)
    # Maximal one-to-one matching avoids reusing a prediction for duplicate gold items.
    edges=[[j for j,x in enumerate(vals) if _item_match(x,g,unit,discrete)] for g in gold]
    pairs={}
    def match(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in pairs or match(pairs[j],seen):
                pairs[j]=i;return True
        return False
    for i in range(len(gold)):
        match(i,set())
    n=len(pairs)
    exact=n==len(gold)==len(vals)
    return {"score":2*n/(len(gold)+len(vals)) if gold or vals else float(exact),
            "exact":exact,"kind":"multi_span"}

@lru_cache(maxsize=1)
def _discrete_count_ids():
    path = DATA / "discrete_counts.jsonl"
    if not path.is_file():
        return frozenset()
    return frozenset(r["id"] for r in read_jsonl(path))


_DISCRETE_EXCLUDE = re.compile(
    r"(?:%|\b(?:percent(?:age)?s?|ratio|ratios|proportion|fraction|average|avg|mean|median|weighted|"
    r"times|multiple|million|millions|thousand|thousands|billion|billions|trillion|trillions|"
    r"bps|basis\s+points?|rate|rates)\b|"
    r"\b(?:percent(?:age)?|relative|rate\s+of)\s+change\b)",
    re.I,
)
_DISCRETE_NOUNS = (
    r"employees|stores|shares|subsidiaries|years|months|days|weeks|quarters|hours|minutes|"
    r"items|transactions|companies|people|persons|students|locations|warrants|subscribers|"
    r"kids|children|customers|users|accounts|clients|members|options|units|awards|notes|"
    r"properties|leases|restaurants|segments|categories|periods|assumptions|countries|"
    r"offices|hotels|branches|plants|facilities|vessels|ships|aircraft|planes|vehicles|"
    r"cars|trucks|books|tickets|apples|eggs|products|projects|contracts|patents|cases|"
    r"claims|directors|officers|executives|engineers|technicians|workers|staff|partners|"
    r"investors|shareholders|stockholders|holders|connections|destinations|plans|grants|"
    r"securities|installations|licenses|agreements|deals|acquisitions|divestitures"
)
_DISCRETE_INCLUDE = re.compile(
    rf"\b(?:how many|number of)\s+(?:[a-z0-9'-]+\s+){{0,3}}(?:{_DISCRETE_NOUNS})\b",
    re.I,
)


def discrete_question(question="", row_id=None, count_ids=None):
    if row_id is not None:
        ids = _discrete_count_ids() if count_ids is None else count_ids
        if row_id in ids:
            return True
    if not question:
        return False
    if _DISCRETE_EXCLUDE.search(question):
        return False
    return bool(_DISCRETE_INCLUDE.search(question))


def score(text,gold,unit="",dataset="",question="",discrete=False,row_id=None):
    ds = (dataset or "").casefold()
    discrete = discrete or discrete_question(question, row_id=row_id)
    pred=final_answer(text)
    if ds=="gsm8k":
        gold=str(gold).rsplit("####",1)[-1].strip()
    if isinstance(gold,list) and len(gold)==1:
        gold=gold[0]
    parsed_gold=parse_scalar(gold)
    numeric_gold=parsed_gold is not None
    if pred is None or is_refusal(text):
        kind="choice" if ds=="mmlu" else "numeric" if numeric_gold else "multi_span" if isinstance(gold,list) else "categorical" if norm(gold).strip(".") in {"yes","no","true","false"} else "text_proxy"
        return {"score":0.0,"exact":False,"kind":kind}
    if ds=="mmlu":
        m=re.fullmatch(r"(?i)\(?([ABCD])\)?\.?\s*",pred)
        exact=bool(m and m.group(1).upper()==str(gold).strip().upper())
        return {"score":float(exact),"exact":exact,"kind":"choice"}
    if numeric_gold:
        req=_requested(unit)
        if ds=="gsm8k" and not (parsed_gold.unit or parsed_gold.currency or req.unit or req.currency) and parsed_gold.value.is_integer():
            discrete=True
        exact=scalar_match(pred,gold,unit,discrete=discrete)
        return {"score":float(exact),"exact":exact,"kind":"numeric"}
    if isinstance(gold,list):
        return _multispan(pred,gold,unit,discrete)
    if norm(gold).strip(".") in {"yes","no","true","false"}:
        exact=norm(pred).strip(".!")==norm(gold).strip(".")
        return {"score":float(exact),"exact":exact,"kind":"categorical"}
    exact=_text_exact(pred,gold)
    return {"score":token_f1(pred,gold),"exact":exact,"kind":"text_proxy"}

# Numeric tokens in repeated years and alphanumeric IDs are not fresh financial
# assertions. An amount stated as a final answer is still counted, even when it
# happens to equal a year in the question.
_NUMBER_TOKEN = re.compile(r"(?<!\w)[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?!\w)")
_DENIAL = re.compile(
    r"^(?:(?:there is|there's)\s+)?(?:insufficient (?:evidence|information|data)|not enough (?:evidence|information)|"
    r"(?:i|we)\s+(?:cannot|can't|can not)\s+(?:answer|determine|calculate|provide)|"
    r"(?:the |this )?(?:excerpt|report|document|evidence|information)(?: provided)?\s+(?:does not|doesn't|cannot)\s+"
    r"(?:provide|include|contain|disclose|specify|state|support)|"
    r"(?:it |this |the (?:answer|amount) )?(?:cannot|can't) be determined|not (?:disclosed|provided|specified|available))\b", re.I)


def refusal_flags(text, question, document_id="", check_full_text=False):
    pred = final_answer(text)
    conclusion = pred or text.strip()
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    semantic = bool(re.match(r"^INSUFFICIENT_EVIDENCE\b", conclusion, re.I) or _DENIAL.match(conclusion))
    if not pred and lines:
        semantic |= bool(_DENIAL.match(lines[-1]))
    strict = is_refusal(text)
    # Use the conclusion plus any following lines. With no final marker the
    # response itself is the candidate answer. Fresh numbers remain visible
    # even if a model prefaces an estimate with a refusal.
    tail = re.split(r"(?im)^\s*(?:\*\*)?final answer[ \t]*:[ \t]*", text)[-1]
    masked = text if check_full_text else tail
    for token in re.findall(r"\b[\w-]+\b", question):
        if re.search(r"[a-z_-]", token, re.I) and re.search(r"\d", token):
            masked = re.sub(r"(?<!\w)"+re.escape(token)+r"(?!\w)", "", masked, flags=re.I)
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    if semantic:
        # A citation to the dated source (e.g. AMAZON_2017_10K) and its
        # form number are not themselves invented financial amounts.
        years.update(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)",document_id or ""))
        masked = re.sub(r"\b(?:form\s+)?10[- ]?[kq]\b", "", masked, flags=re.I)
    if parse_scalar(conclusion) is None:
        for year in years:
            masked = re.sub(r"(?<![\w$€£.,])\b"+year+r"\b(?![.,]\d|\s*(?:%|million|billion|dollars))", "", masked, flags=re.I)
    numeric_claim = bool(_NUMBER_TOKEN.search(masked))
    return dict(strict_refusal=strict, semantic_refusal=semantic, hallucinated_numeric=numeric_claim)


def relaxed_numeric(text, gold, unit, dataset, question="", discrete=False, row_id=None):
    ds = (dataset or "").casefold()
    if ds not in {"gsm8k", "finqa"}:
        return None
    if ds == "gsm8k":
        gold = str(gold).rsplit("####", 1)[-1].strip()
    if parse_scalar(gold) is None:
        return None
    pred = final_answer(text)
    if not pred:
        return False
    # Only the terminal scalar in the marked conclusion is eligible. Preserve
    # accounting negatives, currency and scales; reject a range or alternatives.
    if re.search(r"\bor\b|\bbetween\b|\d\s*[-–]\s*\d", pred, re.I):
        return False
    # Strip prose only before the last number, preserving adjacent accounting
    # signs and currency. A terminal count noun is permitted only in GSM8K.
    candidate = pred
    if parse_scalar(candidate) is None:
        lead = "|".join(re.escape(c) for c in sorted(CURRENCIES, key=len, reverse=True))
        match = re.search(rf"(?<![\w.,+($£€-])((?:(?:{lead})\s*)?\(?\s*[+-]?[$£€]?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)\)?(?: *[%a-z£€$]+(?: [a-z]+)?)?)[.!]?$", pred, re.I)
        if not match:
            return False
        candidate = match.group(1).strip()
        candidate = re.sub(r"\s+(?:US )?dollars?\b"," USD",candidate,flags=re.I)
        if ds == "gsm8k" and not parse_scalar(candidate):
            candidate = re.sub(r"(?<=\d)\s+(?:apples|people|books|items|students|tickets)\.?$","",candidate,flags=re.I)
    use_discrete = False if ds == "gsm8k" else (discrete or discrete_question(question, row_id=row_id))
    return scalar_match(candidate,gold,unit,rel_tol=.01,discrete=use_discrete)


def grpo_reward(completions, ground_truth, unit, discrete=None, answerable=None, question=None, document_id=None, **kwargs):
    rewards = []
    for i, (completion, truth, scale) in enumerate(zip(completions, ground_truth, unit)):
        if isinstance(completion, list):
            completion = completion[-1]["content"]
        try:
            gold = json.loads(truth)
        except (TypeError, ValueError):
            gold = truth
        if isinstance(gold, list) and len(gold) == 1:
            gold = gold[0]
        is_unanswerable = (
            (answerable is not None and answerable[i] is not None and not bool(answerable[i]))
            or (isinstance(gold, str) and norm(gold).strip(" .!?") == REFUSAL.casefold())
        )
        if is_unanswerable:
            q = question[i] if question is not None else ""
            doc = document_id[i] if document_id is not None else ""
            marker_count = len(re.findall(r"(?im)^\s*(?:\*\*)?final answer[ \t]*:", completion))
            flags = refusal_flags(completion, q, doc, check_full_text=True)
            rewards.append(1.0 if (marker_count == 1 and flags["strict_refusal"] and not flags["hallucinated_numeric"]) else 0.0)
            continue
        pred = final_answer(completion)
        if pred is None or is_refusal(completion):
            rewards.append(0.0)
            continue
        p, g = parse_scalar(pred), parse_scalar(gold)
        is_discrete = bool(discrete and discrete[i])
        if p is None or g is None or (p.value < 0) != (g.value < 0):
            rewards.append(0.0)
            continue
        if scalar_match(pred, gold, scale, discrete=is_discrete):
            rewards.append(1.0)
            continue
        if scalar_match(pred, gold, scale, rel_tol=0.01, discrete=is_discrete):
            rewards.append(0.7)
            continue
        rewards.append(0.0)
    return rewards
