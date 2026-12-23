import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from finance_llm.answers import scalar_match
from finance_llm.common import DATA, ROOT, finance_messages, read_jsonl, training_messages
from finance_llm.eval_progress import Progress, batches, generated_span
from finance_llm.evaluate import evaluate, eval_files
from finance_llm.metrics import discrete_question, score, refusal_flags, relaxed_numeric, grpo_reward
from finance_llm.retrieval import Retrieval
from finance_llm.smoke_review import review as smoke_review
from finance_llm.train import cosine_budget, mixed_grpo_records
from finance_llm import run


@pytest.mark.parametrize("pred,gold,unit,exact",[
    ("2018","2019","",False), ("2019.0",2019,"",True), ("USD 2019",2019,"",False),
    ("2018","2019","million",True), ("2199","2200","",True)])
def test_year_or_amount(pred,gold,unit,exact):
    assert scalar_match(pred,gold,unit) is exact


def test_multiyear_and_counts():
    assert score("Final answer: 2017 ; 2019", ["2018","2019"])["score"]==.5
    assert not score("Final answer: 4999",5000,question="How many stores were there?")["exact"]
    assert not score("Final answer: 4999",5000,discrete=True)["exact"]
    assert score("Final answer: 2001 ; 2000",[2000,2001])["exact"]


@pytest.mark.parametrize("gold",["yes","No",True,"false"])
def test_categorical_missing_and_refusal(gold):
    for text in ("No final line.", "Final answer: INSUFFICIENT_EVIDENCE"):
        assert score(text,gold)=={"score":0.,"exact":False,"kind":"categorical"}


@pytest.mark.parametrize("text,strict,semantic,numeric",[
    ("Final answer: INSUFFICIENT_EVIDENCE",True,True,False),
    ("Final answer: INSUFFICIENT_EVIDENCE. No item INV-2029A was disclosed for 2029.",False,True,False),
    ("The excerpt does not provide the requested figure.",False,True,False),
    ("Final answer: INSUFFICIENT_EVIDENCE\nMy estimate is $19.",False,True,True),
    ("Final answer: 2029",False,False,True), ("Final answer: $2029 million.",False,False,True),
    ("Final answer: INSUFFICIENT_EVIDENCE.\nThe 2017 10-K only covers 2017.",False,True,False),
    ("Final answer: 19feee01",False,False,False)])
def test_refusal_indicators(text,strict,semantic,numeric):
    assert refusal_flags(text,"What about item INV-2029A in 2029?","AMAZON_2017_10K")==dict(
        strict_refusal=strict, semantic_refusal=semantic, hallucinated_numeric=numeric)


@pytest.mark.parametrize("response,gold,unit,dataset,expected",[
    ("Final answer: Net income was $(426) million.","-426","million","FinQA",True),
    ("Final answer: It was EUR 100.","$100","","FinQA",False),
    ("Final answer: The total is 99.1.",100,"","GSM8K",True),
    ("Final answer: The total is 97.",100,"","GSM8K",False),
    ("Final answer: It was 2018.",2019,"","FinQA",False),
    ("Final answer: The answer is 99 apples.","work #### 100","","GSM8K",True),
    ("Final answer: It is 10 or 100.",100,"","GSM8K",False),
    ("There are 100.",100,"","GSM8K",False),
    ("Final answer: A","A","","MMLU",None)])
def test_auxiliary(response,gold,unit,dataset,expected):
    assert relaxed_numeric(response,gold,unit,dataset) is expected


def test_reward_ladder_and_dimensions():
    texts=["", "Final answer: -100", "Final answer: EUR 100", "Final answer: USD 50",
           "Final answer: INSUFFICIENT_EVIDENCE", "Final answer: USD 99.2", "Final answer: $100"]
    rewards=grpo_reward(texts,['"$100"']*len(texts),[""]*len(texts),answerable=[True]*len(texts))
    assert rewards==pytest.approx([0.,0.,0.,0.,0.,0.7,1.])
    assert grpo_reward(["Final answer: 2018"],["2019"],[""])==[0.]
    assert grpo_reward(["Final answer: 4999"],["5000"],[""],discrete=[True])==[0.]
    assert grpo_reward(
        ["Final answer: INSUFFICIENT_EVIDENCE","Final answer: 500","Final answer: INSUFFICIENT_EVIDENCE\nEstimate: $5"],
        ['"INSUFFICIENT_EVIDENCE"']*3,[""]*3,answerable=[False]*3)==[1.,0.,0.]


def test_grpo_stratified_sampling():
    class WordTokenizer:
        eos_token_id=0
        def apply_chat_template(self,messages,tokenize,add_generation_prompt):
            text=" ".join(m["content"] for m in messages)
            return list(range(len(text.split()) + (1 if add_generation_prompt else 0)))

    tok=WordTokenizer()
    rows=read_jsonl(DATA/"grpo.jsonl")
    assert len(rows)==2000
    assert sum(r.get("answerable",True) is not False for r in rows)==1800
    assert sum(r.get("answerable",True) is False for r in rows)==200

    # Formal 800 = 720 answerable + 80 unanswerable
    full_recs, full_dropped, full_quotas = mixed_grpo_records(rows, tok, 2048, 800, 42)
    assert len(full_recs)==800
    assert full_quotas=={"answerable":720,"unanswerable":80}
    assert sum(r["answerable"] for r in full_recs)==720
    assert sum(not r["answerable"] for r in full_recs)==80
    assert all(not r["discrete"] for r in full_recs if not r["answerable"])

    # Smoke 8 = 6 answerable + 2 unanswerable
    smoke_recs, _, smoke_quotas = mixed_grpo_records(rows, tok, 2048, 8, 42)
    assert len(smoke_recs)==8
    assert smoke_quotas=={"answerable":6,"unanswerable":2}
    assert sum(r["answerable"] for r in smoke_recs)==6
    assert sum(not r["answerable"] for r in smoke_recs)==2

    # Prompt-length filtering drops overly long prompts while still meeting stratified quotas
    long_row={**rows[0], "context":"word " * 2500}
    recs_filtered, dropped, quotas = mixed_grpo_records([long_row] + rows[1:], tok, 2048, 8, 42)
    assert len(recs_filtered)==8 and dropped>=1 and quotas=={"answerable":6,"unanswerable":2}


def test_input_has_no_answerability_or_unit_label():
    r=dict(question="Revenue?",answer="4",unit="million",document_id="d",context="Report.")
    assert finance_messages(r,"Report.")==finance_messages(dict(r,answerable=False),"Report.")
    assert "million" not in finance_messages(r,"Report.")[1]["content"]
    assert "million" in finance_messages(r,"Report.",include_unit_hint=True)[1]["content"]
    assert training_messages(dict(r,dataset="GSM8K",reasoning="2 + 2"),True)[-1]["content"]=="2 + 2\nFinal answer: 4"


def test_company_option(tmp_path):
    path=tmp_path/"chunks.jsonl"
    docs=["financebench:ACME_2017_10K","financebench:ACME_2018_10K","financebench:OTHER_2018_10K"]
    rows=[{"document_id":d,"text":t} for d,t in zip(docs,["cash","inventory","inventory"])]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    assert Retrieval(path,docs[:1],"company").search(docs[0],"inventory",1)[0]["document_id"]==docs[1]
    assert Retrieval(path,docs[:1]).search(docs[0],"inventory",1)[0]["document_id"]==docs[0]


def test_generation_lengths():
    assert generated_span([1,2,0,0],[2,3],4)==([1,2],False)
    assert generated_span([1,1,3],[2,3],3)==([1,1,3],False)
    assert generated_span([7,8,9],2,3)==([7,8,9],True)


def test_batch_members_fixed_and_smoke_separate():
    rows=[
        ({"id":"a","dataset":"FinQA","answerable":True},[1,2,3,4,5]),
        ({"id":"1","dataset":"GSM8K","answerable":True},[1,2,3]),
        ({"id":"b","dataset":"FinQA","answerable":True},[1,2]),
        ({"id":"c","dataset":"FinQA","answerable":False},[1]),
        ({"id":"3","dataset":"GSM8K","answerable":True},[1,2]),
        ({"id":"d","dataset":"FinQA","answerable":True},[1,2]),
    ]
    gsm = lambda groups:[[r[0]["id"] for r in g] for g in groups if g[0][0]["dataset"]=="GSM8K"]
    fin_ans = lambda groups:[[r[0]["id"] for r in g] for g in groups if g[0][0]["dataset"]=="FinQA" and g[0][0].get("answerable",True)]
    fin_unans = lambda groups:[[r[0]["id"] for r in g] for g in groups if g[0][0]["dataset"]=="FinQA" and not g[0][0].get("answerable",True)]
    assert gsm(batches(rows,2))==gsm(batches(list(reversed(rows)),2))==[["3","1"]]
    # Within each (dataset, answerable) group, sorted by (len(prompt_ids), id) without mixing groups.
    assert fin_ans(batches(rows,2))==[["b","d"],["a"]]
    assert fin_unans(batches(rows,2))==[["c"]]
    assert not set(eval_files("test",True)) & set(eval_files("test",False))


def test_time_cosine():
    assert [cosine_budget(i,.05) for i in [0,.05,1,1.1]]==[0.,1.,0.,0.]
    assert 0<cosine_budget(.7,.05)<cosine_budget(.4,.05)<1


def test_oracle_resume_through_generator(tmp_path):
    import torch

    class Tokenizer:
        pad_token_id=0
        eos_token_id=2
        def apply_chat_template(self,messages,**kw):return [40,41,42]
        def decode(self,ids,**kw):return "Final answer: 4"

    class Generator:
        device="cpu"
        generation_config=SimpleNamespace(eos_token_id=[2,3])
        def __init__(self,interrupt=False):
            self.calls=0
            self.interrupt=interrupt
        def generate(self,input_ids,**kw):
            self.calls+=1
            if self.calls==2 and self.interrupt:raise RuntimeError("simulated interruption")
            tails=[[5,2,0] if i==0 else [5,6,7] for i in range(len(input_ids))]
            return torch.cat([input_ids,torch.tensor(tails)],dim=-1)

    rows=[dict(id=str(i),dataset="FinQA",context="Report",question="Revenue?",document_id="D",answer=4,unit="") for i in range(3)]
    cfg={"eval":{"batch_size":2,"max_prompt_tokens":80,"max_new_tokens":3}}
    def run_once(model,loc):
        return evaluate(model,Tokenizer(),cfg,rows,"oracle",progress=Progress(loc,{"model":"tiny","mode":"oracle"}))
    with pytest.raises(RuntimeError,match="simulated"):
        run_once(Generator(True),tmp_path/"resumed")
    model=Generator()
    resumed=run_once(model,tmp_path/"resumed")
    assert model.calls==1 and resumed==run_once(Generator(),tmp_path/"fresh")
    assert [r["generated_tokens"] for r in resumed]==[2,3,2]
    assert [r["hit_max_new_tokens"] for r in resumed]==[False,True,False]
    with pytest.raises(ValueError,match="Incompatible"):
        Progress(tmp_path/"resumed",{"mode":"rag"})

def test_cli_uses_existing_progress(tmp_path,monkeypatch):
    from finance_llm.common import ROOT
    from finance_llm.evaluate import write_evaluation_outputs
    from finance_llm.modeling import load_config
    cfg=load_config(ROOT/"configs/qwen7b_a100.json")
    out=tmp_path/"eval"/"oracle_validation"/"base"
    Progress(out/"progress",{"fixture": True})
    expected=run.eval_expected(cfg,"oracle","validation",True,None)
    def finish(module,*args):
        assert (out/"progress/identity.json").exists()
        write_evaluation_outputs(out,[dict(id=str(i),dataset="FinQA",kind="numeric") for i in range(4)],[],expected)
    monkeypatch.setattr(run,"execute",finish)
    run.evaluate_route(tmp_path,"unused",cfg,"base","validation",True,oracle=True)
    assert not (tmp_path/"_interrupted").exists()


def test_selection_and_six_route_adapters(tmp_path,monkeypatch):
    from finance_llm.answers import SCORER_VERSION
    from finance_llm.common import ROOT
    from finance_llm.modeling import load_config
    cfg=load_config(ROOT/"configs/qwen7b_a100.json")
    assert run.ALL_ROUTES==("base","base_rag","sft","cpt_sft","sft_grpo","best_rag")
    assert not hasattr(run,"RAG_ROUTES") and not hasattr(run,"CONTROLS") and not hasattr(run,"publish_best_rag")
    monkeypatch.setattr(run,"complete_train",lambda path:True)
    assert run.adapter_for(tmp_path,cfg,"base") is None
    assert run.adapter_for(tmp_path,cfg,"base_rag") is None
    assert run.adapter_for(tmp_path,cfg,"sft")==tmp_path/"sft/01_sft/adapter"
    assert run.adapter_for(tmp_path,cfg,"cpt_sft")==tmp_path/"cpt_sft/02_sft/adapter"
    assert run.adapter_for(tmp_path,cfg,"sft_grpo")==tmp_path/"sft_grpo/02_grpo/adapter"
    assert run.adapter_for(tmp_path,cfg,"sft_rag")==tmp_path/"sft/01_sft/adapter"
    assert run.adapter_for(tmp_path,cfg,"cpt_sft_rag")==tmp_path/"cpt_sft/02_sft/adapter"
    assert run.adapter_for(tmp_path,cfg,"sft_grpo_rag")==tmp_path/"sft_grpo/02_grpo/adapter"
    for removed in ("sft_45m","cpt_only","cpt_only_rag","unknown_rag"):
        with pytest.raises(KeyError):
            run.adapter_for(tmp_path,cfg,removed)
    rag_scores={"sft_rag":.1,"cpt_sft_rag":.2,"sft_grpo_rag":.05}
    expected_calls=[]
    def fake_expected(c,mode,split,smoke,adapter):
        expected_calls.append((mode,split,smoke,adapter))
        return {"mode":mode,"split":split}
    monkeypatch.setattr(run,"eval_expected",fake_expected)
    monkeypatch.setattr(run,"read_completed_eval",lambda p,expected:{"domain_score":rag_scores[p.name]})
    s=run.selection_record(tmp_path,cfg,True)
    assert [(m,sp,sm) for m,sp,sm,_ in expected_calls]==[("rag","validation",True)]*3
    assert [ad for *_,ad in expected_calls]==[
        tmp_path/"sft/01_sft/adapter",
        tmp_path/"cpt_sft/02_sft/adapter",
        tmp_path/"sft_grpo/02_grpo/adapter",
    ]
    assert s=={
        "best_route":"cpt_sft",
        "scoring_version":SCORER_VERSION,
        "selection_metric":"validation rag domain_score",
        "validation_scores":{"sft":.1,"cpt_sft":.2,"sft_grpo":.05},
        "tie_break_order":["sft","cpt_sft","sft_grpo"],
    }
    assert "best_open_route" not in s and "open_validation_scores" not in s
    assert run.best_rag_source(s)=="cpt_sft"
    # Tie breaks in TRAIN_ROUTES order.
    rag_scores["sft_rag"]=.2
    s_tie=run.selection_record(tmp_path,cfg,True)
    assert s_tie["best_route"]=="sft"


def test_discrete_scalar_guards_and_dataset_regressions():
    # Percent, scale units, and non-integer golds must retain numeric tolerance even with discrete=True.
    assert scalar_match("-28.01%","-28%","",discrete=True)
    assert scalar_match("18.41%","18.4%","",discrete=True)
    assert scalar_match("102.51","102.5","",discrete=True)
    assert scalar_match("71613.34","71613.33","",discrete=True)
    assert scalar_match("26582 thousand",26581,"thousand",discrete=True)
    assert scalar_match("1000.5 million",1000,"million",discrete=True)
    assert scalar_match("1000.5 billion",1000,"billion",discrete=True)
    # Bare integer count with discrete=True enforces exact equality.
    assert not scalar_match("4999",5000,"",discrete=True)
    assert scalar_match("5000",5000,"",discrete=True)

    # Regex exclusions vs count nouns & discrete_counts.jsonl priority.
    assert not discrete_question("What was the percent change in the number of shares?")
    assert not discrete_question("What is the average number of shares withheld per month?")
    assert not discrete_question("What is the ratio of the number of employees?")
    assert not discrete_question("How many shares were issued in millions?")
    assert not discrete_question("How many times did inventory turn over?")
    assert discrete_question("How many warrants did the company issue altogether?")
    assert discrete_question("What is the change in the number of IPTV retail subscribers in 2019?")
    assert discrete_question("How many kids are there in Soda?")
    # discrete_counts.jsonl overrides regex exclusions (e.g., threshold containing 'thousand').
    ft = read_jsonl(DATA/"finance_test.jsonl")
    fv = read_jsonl(DATA/"finance_validation.jsonl")
    gr = read_jsonl(DATA/"grpo.jsonl")
    gt = read_jsonl(DATA/"general_test.jsonl")
    assert discrete_question(ft[257]["question"], row_id=ft[257]["id"])
    # Previously false-positive rows must NOT be classified as discrete.
    assert not discrete_question(ft[371]["question"], row_id=ft[371]["id"])  # -28%
    assert not discrete_question(ft[830]["question"], row_id=ft[830]["id"])  # 18.4%
    assert not discrete_question(fv[80]["question"], row_id=fv[80]["id"])    # 102.5
    gr_by_id = {r["id"]: r for r in gr}
    row_avg = gr_by_id["3ea3d796981bf2ce8f3ec175"]
    assert not discrete_question(row_avg["question"], row_id=row_avg["id"])  # 71613.33
    # Real count questions in finance_test.jsonl lines 560, 615, 685 must reject off-by-1.
    for line_no in (560, 615, 685):
        row = ft[line_no - 1]
        gold_int = int(str(row["answer"]).replace(",",""))
        assert score(f"Final answer: {gold_int}", row["answer"], row.get("unit",""), row["dataset"], row["question"], row_id=row["id"])["exact"]
        assert not score(f"Final answer: {gold_int - 1}", row["answer"], row.get("unit",""), row["dataset"], row["question"], row_id=row["id"])["exact"]
    # GSM8K line 128 (6,277 vs 6,278): exact integer on main metric, 1% tolerance on relaxed_numeric.
    gsm_row = gt[127]
    for ds_name in ("GSM8K", "gsm8k"):
        assert score("Final answer: 6,277", gsm_row["answer"], "", ds_name, gsm_row["question"])["exact"]
        assert not score("Final answer: 6,278", gsm_row["answer"], "", ds_name, gsm_row["question"])["exact"]
        assert relaxed_numeric("Final answer: 6,278", gsm_row["answer"], "", ds_name, gsm_row["question"]) is True
    # GSM8K exact integer applies even without a 'how many' phrasing.
    assert not score("Final answer: 6278", "work #### 6277", "", "gsm8k", "Compute the total.")["exact"]
    assert relaxed_numeric("Final answer: 6278", "work #### 6277", "", "gsm8k", "Compute the total.") is True


def test_six_route_validate_test_report_and_oracle(tmp_path, monkeypatch):
    import csv, sys
    from finance_llm.answers import SCORER_VERSION
    from finance_llm.evaluate import write_evaluation_outputs
    from finance_llm.modeling import load_config

    assert run.ALL_ROUTES == ("base", "base_rag", "sft", "cpt_sft", "sft_grpo", "best_rag")

    cfg_path = ROOT/"configs/qwen7b_a100.json"
    cfg = load_config(cfg_path)
    run.ensure_run_config(tmp_path, cfg, True)
    # Create fake completed training stages so adapter_for and report can read them.
    for route, stages in run.plan(cfg).items():
        for i, (stage, minutes) in enumerate(stages, 1):
            d = tmp_path/route/f"{i:02d}_{stage}"
            (d/"adapter").mkdir(parents=True)
            (d/"adapter/adapter_config.json").write_text("{}")
            (d/"adapter/adapter_model.safetensors").write_bytes(f"weights-{route}-{stage}".encode())
            (d/"stage_metrics.json").write_text(json.dumps({
                "stage": stage, "global_steps": 4, "scoring_version": SCORER_VERSION,
                "train_seconds": minutes * 60, "total_wall_seconds": minutes * 60 + 5,
                "gpu_hours_train": minutes / 60,
            }))

    # Closed-book validation winner (sft=0.45) differs from RAG validation winner (cpt_sft_rag=0.65).
    val_scores = {
        "base": 0.1, "base_rag": 0.2,
        "sft": 0.45, "cpt_sft": 0.3, "sft_grpo": 0.25,
        "sft_rag": 0.5, "cpt_sft_rag": 0.65, "sft_grpo_rag": 0.55,
    }
    calls = []

    def fake_execute(module, *args):
        assert module == "finance_llm.evaluate"
        opts = {}
        it = iter(args)
        for token in it:
            if token == "--smoke":
                opts["smoke"] = True
            elif str(token).startswith("--"):
                opts[str(token)[2:]] = next(it)
        out = Path(opts["out"])
        route = out.name
        mode = opts["mode"]
        split = opts["split"]
        ad = Path(opts["adapter"]) if "adapter" in opts else None
        calls.append((split, mode, route, ad))
        exp = run.eval_expected(cfg, mode, split, True, ad)
        out.mkdir(parents=True, exist_ok=True)
        rows = [{"id": f"r{i}", "dataset": "FinQA", "kind": "numeric"} for i in range(exp["count"])]
        sc = val_scores[route] if split == "validation" else 0.5
        metrics = {**exp, "domain_score": sc, "domain_exact_accuracy": sc,
                   "general_accuracy": 0.5, "hallucination_rate": 0.1, "unsupported_final_number_rate": 0.05,
                   "strict_refusal_rate": 0.8, "semantic_refusal_rate": 0.9, "hallucinated_numeric_rate": 0.05,
                   "answerable_refusal_rate": 0.0, "answerable_semantic_refusal_rate": 0.0,
                   "gpu_hours_inference": 0.1, "index_load_seconds": 0.2, "gpu": "A100",
                   "by_dataset": {"GSM8K": {"relaxed_numeric_accuracy": 0.6},
                                  "FinQA": {"relaxed_numeric_accuracy": 0.55},
                                  "FinanceBench": {"score": 0.4, "mean_gold_page_recall": 0.75}}}
        write_evaluation_outputs(out, rows, [], metrics)

    monkeypatch.setattr(run, "execute", fake_execute)

    # 1. validate: runs base/base_rag + closed & RAG TRAIN_ROUTES -> select() by RAG domain_score -> sync best_rag without duplicate eval
    monkeypatch.setattr(sys, "argv", ["run", "validate", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
    run.main()
    assert [(s, m, r) for s, m, r, _ in calls] == [
        ("validation", "closed", "base"),
        ("validation", "rag", "base_rag"),
        ("validation", "closed", "sft"),
        ("validation", "closed", "cpt_sft"),
        ("validation", "closed", "sft_grpo"),
        ("validation", "rag", "sft_rag"),
        ("validation", "rag", "cpt_sft_rag"),
        ("validation", "rag", "sft_grpo_rag"),
    ]
    assert [ad for _, _, _, ad in calls[5:]] == [
        tmp_path/"sft/01_sft/adapter",
        tmp_path/"cpt_sft/02_sft/adapter",
        tmp_path/"sft_grpo/02_grpo/adapter",
    ]
    sel = json.loads((tmp_path/"selection.json").read_text())
    assert sel["best_route"] == "cpt_sft"
    assert sel["selection_metric"] == "validation rag domain_score"
    assert sel["scoring_version"] == SCORER_VERSION
    assert sel["validation_scores"] == {"sft": 0.5, "cpt_sft": 0.65, "sft_grpo": 0.55}
    assert sel["tie_break_order"] == ["sft", "cpt_sft", "sft_grpo"]
    assert "best_open_route" not in sel and "open_validation_scores" not in sel
    assert run.adapter_for(tmp_path, cfg, "best_rag") == tmp_path/"cpt_sft/02_sft/adapter"
    best_val_exp = run.eval_expected(cfg, "rag", "validation", True, tmp_path/"cpt_sft/02_sft/adapter")
    best_val_metrics = run.read_completed_eval(tmp_path/"eval/validation/best_rag", best_val_exp)
    assert best_val_metrics["domain_score"] == 0.65

    # Re-running validate reuses all completed validation evaluations and synced best_rag without calling execute.
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["run", "validate", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
    run.main()
    assert calls == []

    # Stale validation best_rag (e.g. from a different adapter) is archived and re-synced from the winning RAG route.
    import shutil
    shutil.rmtree(tmp_path/"eval/validation/best_rag")
    shutil.copytree(tmp_path/"eval/validation/sft_rag", tmp_path/"eval/validation/best_rag")
    run._sync_best_rag_validation(tmp_path, cfg, True)
    assert list((tmp_path/"_interrupted").rglob("metrics.json"))
    assert run.read_completed_eval(tmp_path/"eval/validation/best_rag", best_val_exp)["domain_score"] == 0.65

    # Tampered selection.json (route or selection_metric) is rejected before test.
    for bad_sel in ({**sel, "best_route": "sft"}, {**sel, "selection_metric": "validation domain_score"}):
        (tmp_path/"selection.json").write_text(json.dumps(bad_sel))
        monkeypatch.setattr(sys, "argv", ["run", "test", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
        with pytest.raises(ValueError, match="Selection does not match"):
            run.main()
    (tmp_path/"selection.json").write_text(json.dumps(sel))

    # 2. test: directly evaluates all 6 ALL_ROUTES (best_rag uses best_route's adapter directly)
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["run", "test", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
    run.main()
    assert [(s, m, r) for s, m, r, _ in calls] == [
        ("test", "closed", "base"),
        ("test", "rag", "base_rag"),
        ("test", "closed", "sft"),
        ("test", "closed", "cpt_sft"),
        ("test", "closed", "sft_grpo"),
        ("test", "rag", "best_rag"),
    ]
    assert calls[-1][3] == tmp_path/"cpt_sft/02_sft/adapter"

    # 3. report: generates 6-row stage_comparison.json and stage_comparison.csv with v3 diagnostic columns
    monkeypatch.setattr(sys, "argv", ["run", "report", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
    run.main()
    comp_list = json.loads((tmp_path/"stage_comparison.json").read_text())
    assert [r["route"] for r in comp_list] == list(run.ALL_ROUTES)
    comp = {r["route"]: r for r in comp_list}
    assert comp["best_rag"]["adapter_route"] == "cpt_sft" and comp["best_rag"]["training_budget_hours"] == 1.5
    assert comp["base"]["adapter_route"] == "base" and comp["base"]["training_budget_hours"] == 0.0
    assert comp["base_rag"]["adapter_route"] == "base_rag" and comp["base_rag"]["training_budget_hours"] == 0.0
    for col in ("strict_refusal_rate", "semantic_refusal_rate", "hallucinated_numeric_rate",
                "gsm8k_relaxed_numeric", "finqa_relaxed_numeric", "answerable_refusal_rate",
                "answerable_semantic_refusal_rate", "financebench_page_recall"):
        assert col in comp["best_rag"]
    with (tmp_path/"stage_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [r["route"] for r in csv_rows] == list(run.ALL_ROUTES)

    # 4. oracle: unchanged 4 routes
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["run", "oracle", "--config", str(cfg_path), "--run", str(tmp_path), "--smoke"])
    run.main()
    assert [(s, m, r) for s, m, r, _ in calls] == [
        ("test", "oracle", "base"),
        ("test", "oracle", "sft"),
        ("test", "oracle", "cpt_sft"),
        ("test", "oracle", "sft_grpo"),
    ]


def test_smoke_review_separates_technical_and_metric_warnings(tmp_path):
    from finance_llm.answers import SCORER_VERSION
    from finance_llm.evaluate import write_evaluation_outputs
    from finance_llm.modeling import load_config

    cfg = load_config(ROOT/"configs/qwen7b_a100.json")
    run.ensure_run_config(tmp_path, cfg, True)
    for route, stages in run.plan(cfg).items():
        for i, (stage, _) in enumerate(stages, 1):
            d = tmp_path/route/f"{i:02d}_{stage}"
            (d/"adapter").mkdir(parents=True)
            (d/"adapter/adapter_config.json").write_text("{}")
            (d/"adapter/adapter_model.safetensors").write_bytes(b"x")
            logs = [{"frac_reward_zero_std": 0.9, "grad_norm": 0.0, "loss": 0.5}] if stage == "grpo" else [{"loss": 1.2}]
            (d/"stage_metrics.json").write_text(json.dumps({
                "stage": stage, "global_steps": 8, "scoring_version": SCORER_VERSION,
                "training_loss": 0.5, "train_seconds": 16.0,
                "peak_allocated_bytes": int(20 * 2**30), "peak_reserved_bytes": int(24 * 2**30),
                "kl_reference": str(tmp_path/"sft_grpo/01_sft/adapter") if stage == "grpo" else None,
                "log_history": logs,
            }))
    for route in run.ALL_ROUTES:
        out = tmp_path/"eval/test"/route
        out.mkdir(parents=True, exist_ok=True)
        write_evaluation_outputs(out, [{"id":"1","dataset":"FinQA","kind":"numeric"}], [], {
            "count": 1, "by_dataset": {"validation-controlled": {"semantic_refusal_rate": 0.0, "count": 12}}
        })
    for route in ("base", "cpt_sft", "sft", "sft_grpo"):
        out = tmp_path/"eval/oracle_test"/route
        out.mkdir(parents=True, exist_ok=True)
        write_evaluation_outputs(out, [{"id":"1","dataset":"FinQA","kind":"numeric"}], [], {"count": 1})

    res = smoke_review(tmp_path)
    # Technical checks pass despite small-sample metric warnings.
    assert res["technical_checks_passed"] is True
    assert res["technical_failures"] == []
    assert res["observed_improvement_screen"] is False
    assert len(res["metric_warnings"]) == 3
    assert res["stage_diagnostics"]["sft_grpo/02_grpo"]["sec_per_step"] == 2.0
    assert res["stage_diagnostics"]["sft_grpo/02_grpo"]["peak_allocated_gib"] == 20.0

    # Missing GRPO kl_reference (ref_model) triggers technical hard failure.
    grpo_m = tmp_path/"sft_grpo/02_grpo/stage_metrics.json"
    bad = json.loads(grpo_m.read_text())
    bad["kl_reference"] = None
    grpo_m.write_text(json.dumps(bad))
    res_bad = smoke_review(tmp_path)
    assert res_bad["technical_checks_passed"] is False
    assert any("kl_reference" in msg for msg in res_bad["technical_failures"])


def test_notebook_check_env_and_data_card_synced():
    import ast, importlib.util, sys

    nb_path = ROOT.parent/"CSC5051_B11_A100_Colab_v3.ipynb"
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"
    nb_raw = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb_raw["cells"]
    cell_sources = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]

    if importlib.util.find_spec("nbformat") is not None:
        import nbformat
        sys.path.insert(0, str(ROOT/"scripts"))
        import build_colab_bundle as builder
        nb_disk = nbformat.read(nb_path, as_version=4)
        nb_gen = builder.make_notebook()
        assert [c.source for c in nb_disk.cells] == [c.source for c in nb_gen.cells]
        nbformat.validate(nb_disk)

    full_text = "\n".join(cell_sources)
    for i, (cell, src) in enumerate(zip(cells, cell_sources)):
        if cell.get("cell_type") == "code":
            ast.parse(src, filename=f"cell_{i}")
    # Stale v2/old-GRPO wording removed; v3 details and Oracle verification present.
    for stale in ("产生 4 个 completions", "beta=0。", "六组对照", "未严格拒答代理",
                  "五级阶梯奖励", "0 / 0.2 / 0.4 / 0.7 / 1.0",
                  "sft_grpo_rag", "cpt_only", "sft_45m"):
        assert stale not in full_text
    for expected in ("8 个 completions", "三级奖励（0 / 0.7 / 1.0", "二值拒答奖励",
                     "720 可答 + 80 拒答", "6 可答 + 2 拒答", "beta=0.04", "ref_model",
                     "未语义拒答代理", "best_rag", "missing_oracle", "[WARNING]"):
        assert expected in full_text
    assert f"ALL_ROUTES = {list(run.ALL_ROUTES)!r}".replace("'", '"') in full_text

    check_env_src = (ROOT/"scripts/check_env.py").read_text(encoding="utf-8")
    assert "gradient_accumulation_steps=8" in check_env_src
    assert "num_generations=8" in check_env_src
    assert "generation_batch_size=8" in check_env_src

    card = (ROOT/"data/DATA_CARD.md").read_text(encoding="utf-8")
    assert "B11 v3 金融问答数据卡" in card
    assert "3,147,119" not in card and "processed/cpt/finance_cpt.jsonl" not in card
    for rel in ("manifests/SOURCES_AND_LICENSES.md", "experiment/manifest.json",
                "experiment/tokenizer_audit.json", "experiment/verification.json"):
        assert (ROOT/"data"/rel).is_file()
