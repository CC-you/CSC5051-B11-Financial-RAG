"""Shared financial scalar parsing and answer rendering.

A currency and a scale are separate dimensions. All numeric parsing is anchored
to a complete scalar, so prose, ranges and multiple figures are never guessed.
"""
from __future__ import annotations

import math
import json
import re
import unicodedata
from dataclasses import dataclass

SCORER_VERSION = "financial-v3"

SCALES = {"thousand":1e3,"million":1e6,"billion":1e9}
UNIT_ALIASES = {
    **dict.fromkeys(("k","thousand","thousands"),"thousand"),
    **dict.fromkeys(("m","mn","mm","million","millions"),"million"),
    **dict.fromkeys(("b","bn","billion","billions"),"billion"),
    **dict.fromkeys(("%","percent","per cent","percentage point","percentage points","pp","p.p."),"percent"),
    **dict.fromkeys(("bps","basis point","basis points"),"bps"),
    **dict.fromkeys(("x","times","ratio"),"ratio"),
    **dict.fromkeys(("p","pence"),"pence"),
    **dict.fromkeys(("cent","cents"),"cent"),
    **dict.fromkeys(("per share","/share"),"per share"),
}
CURRENCIES = {
    "$":"usd","us$":"usd","usd":"usd","€":"eur","eur":"eur","£":"gbp","gbp":"gbp",
    "rmb":"cny","cny":"cny","¥":"cny","hkd":"hkd","hk$":"hkd",
    "cad":"cad","c$":"cad","aud":"aud","a$":"aud","au":"aud",
    "jpy":"jpy","nt$":"twd","twd":"twd","sgd":"sgd","s$":"sgd","chf":"chf",
}
def _norm(value):
    return re.sub(r"\s+"," ",str(value)).strip().casefold()

def _alts(values):
    return "(?:"+"|".join(re.escape(k) for k in sorted(values,key=len,reverse=True))+")"

_CURRENCY=_alts(CURRENCIES)
_UNIT=_alts(UNIT_ALIASES)
_NUMBER=re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:[eE][+-]?\d+)?(?![\d.,])|(?<![\d.,])\.\d+(?:[eE][+-]?\d+)?(?![\d.,])")
_PREFIX=re.compile(rf"\s*(?P<s1>[+-])?\s*(?P<c1>{_CURRENCY})?\s*(?P<s2>[+-])?\s*",re.I)
_SUFFIX=re.compile(rf"\s*(?:(?P<u1>{_UNIT})(?:\s*(?P<c2>{_CURRENCY}))?|(?P<c3>{_CURRENCY})(?:\s*(?P<u2>{_UNIT}))?)?\s*",re.I)
_PARENS=re.compile(rf"\s*(?P<before>{_CURRENCY})?\s*\(\s*(?P<inner>[^()]+?)\s*\)\s*(?P<after>[^()]*)",re.I)
_APPROX=re.compile(r"(?i)^\s*(?:approximately|approx\.?|about|around|roughly|~)\s+")

@dataclass(frozen=True)
class Scalar:
    value:float
    unit:str=""
    currency:str=""

def _plain(s):
    numbers=list(_NUMBER.finditer(s))
    if len(numbers)!=1:return None
    match=numbers[0]
    prefix=_PREFIX.fullmatch(s[:match.start()])
    suffix=_SUFFIX.fullmatch(s[match.end():])
    if not prefix or not suffix:return None
    signs=[prefix.group(k) for k in ("s1","s2") if prefix.group(k)]
    if len(signs)>1:return None
    currencies=[CURRENCIES[_norm(v)] for v in (prefix.group("c1"),suffix.group("c2"),suffix.group("c3")) if v]
    if len(set(currencies))>1:return None
    try: value=float(match.group().replace(",",""))
    except ValueError:return None
    if not math.isfinite(value):return None
    if signs==["-"]:value=-value
    parsed_unit=suffix.group("u1") or suffix.group("u2") or ""
    return Scalar(value,UNIT_ALIASES.get(_norm(parsed_unit),""),currencies[0] if currencies else "")

def parse_scalar(value):
    if isinstance(value,bool) or value is None:return None
    if isinstance(value,(int,float)):
        try:v=float(value)
        except (ValueError,OverflowError):return None
        return Scalar(v) if math.isfinite(v) else None
    if not isinstance(value,str):return None
    s=unicodedata.normalize("NFKC",value).strip().replace("−","-")
    s=_APPROX.sub("",s,count=1).strip()
    # Math delimiters, unlike a leading currency symbol, are paired.
    if len(s)>2 and s.startswith("$") and s.endswith("$"):s=s[1:-1].strip()
    if s.endswith("."):s=s[:-1].strip()
    if "(" in s or ")" in s:
        match=_PARENS.fullmatch(s)
        if not match:return None
        inner=match.group("inner")
        # Accounting parentheses mark negative amounts. A plus sign inside
        # such parentheses is contradictory and is not accepted.
        if re.search(r"(?<![eE])\+",inner):return None
        combined=" ".join(v for v in (match.group("before"),inner,match.group("after")) if v)
        scalar=_plain(combined)
        return Scalar(-abs(scalar.value),scalar.unit,scalar.currency) if scalar else None
    # Ratios stated as n:1 have units, not a second independent answer.
    ratio=re.fullmatch(r"\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*:\s*1\s*",s)
    if ratio:
        value=float(ratio.group(1))
        return Scalar(value,"ratio") if math.isfinite(value) else None
    return _plain(s)

def numeric(value):
    """Backwards-compatible public API: (number, explicit unit/currency), or None."""
    scalar=parse_scalar(value)
    return (scalar.value,scalar.unit or scalar.currency) if scalar is not None else None

def _requested(unit):
    value=_norm(unit)
    if not value:return Scalar(1)
    parsed=parse_scalar("1 "+value)
    return parsed if parsed is not None else Scalar(1,UNIT_ALIASES.get(value,value))

def scalar_match(pred,gold,unit="", *, rel_tol=.001, discrete=False):
    g,p=parse_scalar(gold),parse_scalar(pred)
    if g is None or p is None:return False
    requested=_requested(unit)
    gc=g.currency or requested.currency
    pc=p.currency or requested.currency or gc
    if gc and pc and gc!=pc:return False
    gu=g.unit or requested.unit
    # Explicit question unit controls a bare prediction. Otherwise inherit
    # the gold answer's explicit unit when one is available.
    pu=p.unit or requested.unit or gu
    gv,pv=g.value,p.value
    if gu in SCALES or pu in SCALES:
        if gu not in SCALES or pu not in SCALES:return False
        gv*=SCALES[gu];pv*=SCALES[pu]
    elif gu in {"percent","bps"} or pu in {"percent","bps"}:
        if gu not in {"percent","bps"} or pu not in {"percent","bps"}:return False
        gv*=.01 if gu=="bps" else 1
        pv*=.01 if pu=="bps" else 1
    elif gu!=pu and not ({gu,pu}<={"","ratio"}):
        return False
    if (gv<0<pv) or (pv<0<gv):return False
    scaled_or_percent = gu in SCALES or gu in {"percent", "bps"}
    is_discrete = discrete and not scaled_or_percent and gv.is_integer()
    is_year = not (gu or gc) and gv.is_integer() and 1900 <= gv <= 2100
    if is_discrete or is_year:
        return pv == gv and not (not (gu or gc) and (pu or pc))
    return math.isclose(pv,gv,rel_tol=rel_tol,abs_tol=1e-5)

def format_answer(answer,unit=""):
    """Append the annotated scale to each *numeric* list element if absent."""
    requested=_requested(unit)
    def render(value):
        text=re.sub(r"\s+"," ",str(value)).strip()
        scalar=parse_scalar(value)
        if scalar is None:return text
        if requested.unit and not scalar.unit:
            text += "%" if requested.unit=="percent" else " "+str(unit).strip()
        elif requested.currency and not scalar.currency:
            text += " "+str(unit).strip()
        return text
    if isinstance(answer,list):
        items=[render(x) for x in answer]
        if len(items)>1 and any(";" in x for x in items):
            return json.dumps(items,ensure_ascii=False)
        return " ; ".join(items)
    return render(answer)

