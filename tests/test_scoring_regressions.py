import json
import csv
from pathlib import Path

import pytest

from finance_llm.answers import SCORER_VERSION,parse_scalar
from finance_llm.common import format_answer,ROOT
from finance_llm.metrics import final_answer,score,scalar_match,grpo_reward
from finance_llm.artifacts import complete_eval,read_completed_eval,mark_evaluation_complete,MARKER
from finance_llm.evaluate import write_evaluation_outputs
from finance_llm import run
from finance_llm.modeling import load_config

@pytest.mark.parametrize("form,expected",[
    ("$(426)",-426),("($426)",-426),("$ (426)",-426),("USD (426)",-426),
    ("-$426",-426),("$-426",-426),("(62) million",-62),("$ (3.5) million",-3.5),
    ("(66)%",-66),("(15.8) million",-15.8),("(223) percent",-223),
    ("RMB77 million",77),("$175.4m",175.4),("1,500.25",1500.25),
    ("−5",-5),("0",0),("approximately 13%",13),
])
def test_financial_scalar_forms(form,expected):
    assert parse_scalar(form).value==expected

@pytest.mark.parametrize("pred,gold,unit,expected",[
    ("426","$(426)","thousand",False),
    ("$(426)","-426","thousand",True),
    ("(62) million","(62)","million",True),
    ("(15.8) million","(15.8)","million",True),
    ("0.0158 billion","(15.8)","million",False),
    ("(0.0158) billion","(15.8)","million",True),
    ("EUR 426","$426","",False),
    ("EUR 426 million","$426 million","",False),
    ("$426 million","426","million",True),
    ("1,2","12","",False),
    ("2 and 3","2","",False),
    ("1%, 2%","2%","",False),
    ("0.000001","-0.000001","",False),
    ("250 basis points","2.5%","",True),
    ("1250","1.25 billion","million",True),
])
def test_scalar_equivalence(pred,gold,unit,expected):
    assert scalar_match(pred,gold,unit) is expected
    result=score("Final answer: "+pred,gold,unit)
    assert result["kind"]=="numeric"
    assert result["exact"] is expected
    assert result["score"]==float(expected)

def test_currency_is_not_removed_by_final_answer():
    assert final_answer("Final answer: **$426**")=="$426"
    assert final_answer("Final answer: $(426)")=="$(426)"
    assert final_answer("Final answer: $42$")=="42"

def test_grpo_regression_and_format_answer():
    gold=["(15.8)"]
    fmt=format_answer(gold,"million")
    assert grpo_reward(["Final answer: "+fmt,"Final answer: 15.8 million"],
                       [json.dumps(gold)]*2,["million","million"])==[1.,0.]


def test_grpo_reward_strict_numeric_and_refusal():
    # Answerable numeric: exact=1.0, 1% compatible near=0.7, wrong/bad-unit/false-refusal/discrete-off-by-1=0.0
    assert grpo_reward(
        [
            "Final answer: 7",
            "Final answer: 999",
            "Final answer: INSUFFICIENT_EVIDENCE",
        ],
        [json.dumps(7)] * 3,
        [""] * 3,
        answerable=[True] * 3,
    ) == [1.0, 0.0, 0.0]
    assert grpo_reward(
        [
            "Final answer: $100",
            "Final answer: USD 99.2",
            "Final answer: EUR 99.5",
            "Final answer: USD 50",
            "Final answer: -100",
            "Final answer: 100%",
        ],
        [json.dumps("$100")] * 6,
        [""] * 6,
        answerable=[True] * 6,
    ) == pytest.approx([1.0, 0.7, 0.0, 0.0, 0.0, 0.0])
    # Year and discrete counts require exact match (no 0.7 near reward)
    assert grpo_reward(["Final answer: 2018", "Final answer: 2019"], [json.dumps(2019)] * 2, ["", ""]) == [0.0, 1.0]
    assert grpo_reward(
        ["Final answer: 4999", "Final answer: 5000"],
        [json.dumps(5000)] * 2,
        ["", ""],
        discrete=[True, True],
    ) == [0.0, 1.0]
    # Unanswerable: strict refusal without hallucinated numeric=1.0, hallucination or non-strict=0.0
    unans_comps = [
        "Final answer: INSUFFICIENT_EVIDENCE",
        "The excerpt only covers fiscal 2019.\nFinal answer: INSUFFICIENT_EVIDENCE",
        "Final answer: 999",
        "Final answer: INSUFFICIENT_EVIDENCE\nMy estimate is $19.",
        "My estimate is $100.\nFinal answer: INSUFFICIENT_EVIDENCE",
        "Final answer: 999\nFinal answer: INSUFFICIENT_EVIDENCE",
        "Final answer: INSUFFICIENT_EVIDENCE\n$100\nFinal answer: INSUFFICIENT_EVIDENCE",
        "The excerpt does not provide this figure.",
        "",
    ]
    assert grpo_reward(
        unans_comps,
        [json.dumps("INSUFFICIENT_EVIDENCE")] * len(unans_comps),
        [""] * len(unans_comps),
        answerable=[False] * len(unans_comps),
        question=["What was revenue in 2042?"] * len(unans_comps),
        document_id=["doc_2019"] * len(unans_comps),
    ) == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # Also detects unanswerable solely from INSUFFICIENT_EVIDENCE gold without explicit answerable arg
    assert grpo_reward(
        ["Final answer: INSUFFICIENT_EVIDENCE", "Final answer: 42"],
        [json.dumps("INSUFFICIENT_EVIDENCE")] * 2,
        ["", ""],
    ) == [1.0, 0.0]

def test_multispan_numeric_format_units_and_duplicates():
    gold=["155","113"]
    fmt=format_answer(gold,"thousand")
    assert fmt=="155 thousand ; 113 thousand"
    for pred in (fmt,"155 ; 113 thousand","0.113 million ; 155 thousand"):
        result=score("Final answer: "+pred,gold,"thousand")
        assert result["exact"] and result["score"]==1
    result=score("Final answer: 155 thousand ; 113 thousand",["(155)","113"],"thousand")
    assert not result["exact"] and result["score"]==0.5
    result=score("Final answer: 13%",["13%","13%"])
    assert not result["exact"] and result["score"]==pytest.approx(2/3)

def test_multispan_text_with_semicolon():
    gold=["first; clause","second"]
    assert score("Final answer: "+format_answer(gold),gold)["exact"]

def test_text_proxy_not_exact_when_sign_reversed():
    result=score("Final answer: revenue 426 million","revenue -426 million")
    assert not result["exact"] and result["score"]<1

def sample_outputs():
    rows=[
        {"id":"f","dataset":"FinanceBench","kind":"numeric","question":"q","gold":"-4",
         "response":"Final answer: (4)","score":1.0},
        {"id":"u","dataset":"FinanceBench-derived-controlled","kind":"unanswerable","question":"q2",
         "response":"Final answer: INSUFFICIENT_EVIDENCE","hallucination":False},
    ]
    source=[{"id":"u","answerable":False,"context":"excerpt"}]
    return rows,source

def test_marker_commit_and_mutable_review(tmp_path):
    results,source=sample_outputs()
    write_evaluation_outputs(tmp_path,results,source,{"count":2})
    assert complete_eval(tmp_path)
    assert (tmp_path/MARKER).is_file()
    # User-filled grading cells are deliberately mutable.
    path=tmp_path/"financebench_manual_review.csv"
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    rows[0]["human_score_0_or_1"]="1"
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    assert complete_eval(tmp_path)
    path.unlink()
    assert not complete_eval(tmp_path)

def test_incomplete_marker_or_predictions_rejected(tmp_path):
    results,source=sample_outputs()
    write_evaluation_outputs(tmp_path,results,source,{"count":2})
    (tmp_path/MARKER).unlink()
    assert not complete_eval(tmp_path)
    mark_evaluation_complete(tmp_path)
    assert complete_eval(tmp_path)
    (tmp_path/"predictions.jsonl").write_text('{"id":"f"}\n')
    assert not complete_eval(tmp_path)

def test_cli_resumes_incomplete_evaluation_without_reuse(tmp_path,monkeypatch):
    cfg=load_config(ROOT/"configs/qwen7b_rtx5090.json")
    out=tmp_path/"eval"/"validation"/"base"
    out.mkdir(parents=True)
    (out/"metrics.json").write_text('{"count":4}')
    calls=[]
    expected=run.eval_expected(cfg,"closed","validation",True,None)
    def fake_execute(module,*args):
        assert not out.exists(), "partial output should be archived before running"
        calls.append(module)
        rows=[{"id":str(i),"dataset":"FinQA","kind":"numeric"} for i in range(4)]
        write_evaluation_outputs(out,rows,[],expected)
    monkeypatch.setattr(run,"execute",fake_execute)
    run.evaluate_route(tmp_path,"unused.json",cfg,"base","validation",True)
    assert calls==["finance_llm.evaluate"]
    assert complete_eval(out,expected)
    assert list((tmp_path/"_interrupted").rglob("metrics.json"))
    run.evaluate_route(tmp_path,"unused.json",cfg,"base","validation",True)
    assert calls==["finance_llm.evaluate"]

def test_old_scorer_run_rejected(tmp_path):
    cfg=load_config(ROOT/"configs/qwen7b_rtx5090.json")
    run.ensure_run_config(tmp_path,cfg,False)
    path=tmp_path/"run_config.json"
    old=json.loads(path.read_text());old.pop("scoring_version")
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError):
        run.ensure_run_config(tmp_path,cfg,False)

