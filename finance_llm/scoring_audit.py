"""Audit frozen answers, not trained model quality. Reproducible scorer-v2 regression."""
from __future__ import annotations
import json

from .answers import SCORER_VERSION,parse_scalar,format_answer
from .common import DATA,read_jsonl,write_json
from .metrics import score,grpo_reward,refusal_flags

def check_rows(path):
    rows=read_jsonl(path)
    stats={"total":len(rows),"reference_exact":0,"reference_failures":[],"numeric_negative_count":0,
           "sign_reversal_false_positives":[]}
    for row in rows:
        gold=row["answer"];unit=row.get("unit","")
        if row["dataset"]=="GSM8K":
            gold=str(gold).rsplit("####",1)[-1].strip()
        formatted=format_answer(gold,unit)
        result=score("Final answer: "+formatted,gold,unit,row["dataset"])
        if row.get("answerable") is False:
            flags=refusal_flags("Final answer: "+formatted,row["question"],row["document_id"])
            result={"score":float(flags["strict_refusal"]),"exact":flags["semantic_refusal"]}
        if result["exact"] and result["score"]==1:
            stats["reference_exact"]+=1
        else:stats["reference_failures"].append({"id":row["id"],"answer":gold,"unit":unit,"result":result})
        raw=gold[0] if isinstance(gold,list) and len(gold)==1 else gold
        value=parse_scalar(raw)
        if value is not None and value.value<0:
            stats["numeric_negative_count"]+=1
            flip=format_answer(abs(value.value),value.unit or unit)
            if score("Final answer: "+flip,gold,unit,row["dataset"])["exact"]:
                stats["sign_reversal_false_positives"].append(row["id"])
    return stats

def main():
    audit={"scoring_version":SCORER_VERSION,"description":"Reference self-score and sign-flip regression only; no LLM performance claim."}
    for name in ("sft","finance_validation","finance_test","general_test"):
        audit[name]=check_rows(DATA/(name+".jsonl"))
    grpo=read_jsonl(DATA/"grpo.jsonl")
    rewards=[];negative=0;sign_flip=[]
    ans_total=0;ans_reward_1=0;ans_false_refusal_nonzero=[]
    unans_total=0;unans_refusal_1=0;unans_hallucination_nonzero=[]
    for row in grpo:
        a=json.loads(row["ground_truth"]);u=row.get("unit","")
        is_ans=row.get("answerable",True) is not False
        q=row.get("question","");doc=row.get("document_id","")
        formatted=format_answer(a,u)
        r_gold=grpo_reward(["Final answer: "+formatted],[row["ground_truth"]],[u],
                           answerable=[is_ans],question=[q],document_id=[doc])[0]
        rewards.append(r_gold)
        if is_ans:
            ans_total+=1
            if r_gold==1.:
                ans_reward_1+=1
            if grpo_reward(["Final answer: INSUFFICIENT_EVIDENCE"],[row["ground_truth"]],[u],
                           answerable=[True],question=[q],document_id=[doc])!=[0.0]:
                ans_false_refusal_nonzero.append(row["id"])
            value=parse_scalar(a[0] if isinstance(a,list) and len(a)==1 else a)
            if value is not None and value.value<0:
                negative+=1
                flipped=format_answer(abs(value.value),value.unit or u)
                if grpo_reward(["Final answer: "+flipped],[row["ground_truth"]],[u],
                               answerable=[True],question=[q],document_id=[doc])!=[0.0]:
                    sign_flip.append(row["id"])
        else:
            unans_total+=1
            if grpo_reward(["Final answer: INSUFFICIENT_EVIDENCE"],[row["ground_truth"]],[u],
                           answerable=[False],question=[q],document_id=[doc])==[1.0]:
                unans_refusal_1+=1
            if (grpo_reward(["Final answer: 100"],[row["ground_truth"]],[u],
                            answerable=[False],question=[q],document_id=[doc])!=[0.0]
                or grpo_reward(["Final answer: INSUFFICIENT_EVIDENCE\nMy estimate is $100."],
                               [row["ground_truth"]],[u],answerable=[False],question=[q],document_id=[doc])!=[0.0]):
                unans_hallucination_nonzero.append(row["id"])
    wrong_numeric_zero=(
        grpo_reward(["Final answer: 999"],[json.dumps(7)],[""])==[0.0]
        and grpo_reward(["Final answer: USD 50"],[json.dumps("$100")],[""])==[0.0]
        and grpo_reward(["Final answer: EUR 100"],[json.dumps("$100")],[""])==[0.0]
    )
    audit["grpo"]={"total":len(grpo),"answerable_count":ans_total,"unanswerable_count":unans_total,
                   "reference_reward_1":sum(r==1. for r in rewards),
                   "reference_reward_0":sum(r==0. for r in rewards),
                   "answerable_reference_reward_1":ans_reward_1,
                   "unanswerable_refusal_reward_1":unans_refusal_1,
                   "answerable_false_refusal_nonzero":ans_false_refusal_nonzero,
                   "unanswerable_hallucination_nonzero":unans_hallucination_nonzero,
                   "wrong_numeric_zero_check":wrong_numeric_zero,
                   "numeric_negative_count":negative,"sign_reversal_false_positives":sign_flip}
    audit["status"]="PASS" if (all(not audit[k]["reference_failures"] and not audit[k]["sign_reversal_false_positives"]
                           for k in ("sft","finance_validation","finance_test","general_test")) and
                           ans_total==1800 and unans_total==200 and
                           all(r==1. for r in rewards) and unans_refusal_1==unans_total and
                           not ans_false_refusal_nonzero and not unans_hallucination_nonzero and
                           wrong_numeric_zero and not sign_flip) else "FAIL"
    write_json(DATA/"scoring_audit_v3.json",audit)
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    if audit["status"]!="PASS":raise RuntimeError("Scoring audit failed")

if __name__=="__main__":main()

