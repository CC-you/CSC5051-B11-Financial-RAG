import json
import pytest
from finance_llm.common import finance_messages
from finance_llm.metrics import numeric,scalar_match,score,grpo_reward,is_refusal
from finance_llm.prepare import chunk_text, isolate
from finance_llm.retrieval import BM25
from finance_llm.run import plan
from finance_llm.modeling import load_config
from finance_llm.train import sft_records,pack_cpt,grpo_records

def test_numeric_reward():
    assert scalar_match("$1,500",1500)
    assert scalar_match("2.5%",2.5,"percent")
    assert scalar_match("250 bps",2.5,"percent")
    assert scalar_match("1.25 billion",1250,"million")
    assert not scalar_match("0.025",2.5,"percent")
    assert not scalar_match("1 and 2",2)
    assert not scalar_match("1%, 2%",2)
    assert grpo_reward([[{"role":"assistant","content":"Calculation: 1+2\nFinal answer: 3"}],
                       [{"role":"assistant","content":"3 or 4"}]], [json.dumps(3),json.dumps(3)],["",""])==[1.,0.]

def test_score_and_refusal():
    assert score("Reasoning 34\nFinal answer: 10",10)["exact"]
    assert score("Final answer: B","B",dataset="MMLU")["exact"]
    assert score("Final answer: 12","Working\n#### 12",dataset="GSM8K")["exact"]
    assert score("Final answer: alpha ; beta",["beta","alpha"])["exact"]
    assert is_refusal("Final answer: INSUFFICIENT_EVIDENCE")
    assert not is_refusal("Some number 23")
    assert score("Final answer: 999",10)["score"]==0

def test_isolation():
    row=dict(group="G",document_id="D",question="q",context="passage")
    for key in row:
        candidate={k:"different-"+k for k in row}; candidate[key]=row[key]
        assert isolate([candidate],[row])==[]
    assert isolate([dict(group="a",document_id="b",question="c",context="d")],[row])

def test_chunk_and_bm25():
    chunks=list(chunk_text("a b c d e f g",4,1))
    assert chunks==["a b c d","d e f g"]
    bm=BM25([{"text":"revenue decreased 12","chunk":"x"},{"text":"pension plan costs","chunk":"y"}])
    assert bm.search("revenue",1)[0]["chunk"]=="x"

def test_budget_match():
    for f in ("configs/qwen3b.json","configs/qwen7b.json"):
        routes=plan(load_config(f))
        assert len({sum(m for _,m in v) for v in routes.values()})==1

class FakeTokenizer:
    eos_token_id=0
    def encode(self,s,add_special_tokens=False):return [ord(c) for c in s]
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        text="".join("<"+m["role"]+">"+m["content"]+"\n" for m in messages)
        if add_generation_prompt:text+="<assistant>"
        return self.encode(text)

def test_training_records():
    t=FakeTokenizer()
    row=dict(id="x",question="2+2?",context="evidence",answer=4,document_id="x",unit="",reasoning="2+2",ground_truth="4")
    rec,dropped=sft_records([row],t,2048,1)
    assert len(rec)==1 and dropped==0
    prefix=len(t.apply_chat_template(finance_messages(row,"evidence"),True,True))
    assert rec[0]["labels"][:prefix]==[-100]*prefix and rec[0]["labels"][prefix:]==rec[0]["input_ids"][prefix:]
    assert grpo_records([row],t,2048,1)[0][0]["ground_truth"]=="4"
    packed=list(pack_cpt([{"text":"a"*80}],t,32))
    assert len(packed)==2 and packed[0]["input_ids"]==packed[0]["labels"]

