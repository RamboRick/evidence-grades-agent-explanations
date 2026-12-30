"""Proposal family pilot: local Qwen judge names the failing step.
Same injected failures as audit pilot, first N retail cases."""
import copy, json, os, random, re, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/xai-trajectory-boundary/experiments"))
os.chdir(os.path.expanduser("~/workspace/xai-trajectory-boundary"))
import pilot_tau2 as P
from llama_cpp import Llama
N=int(os.environ.get("N","20"))
llm=Llama(model_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf", n_ctx=4096, verbose=False)
rng=random.Random(P.SEED); rows=[]; t0=time.time()
for domain,(env_ctor,get_tasks) in P.DOMAINS.items():
    if domain!="retail": continue
    tasks=get_tasks(); rng.shuffle(tasks); done=0
    for task in tasks:
        if done>=N: break
        crit=task.evaluation_criteria
        if not crit or not crit.actions or not (2<=len(crit.actions)<=8): continue
        if task.initial_state is not None: continue
        actions=[{"name":a.name,"arguments":copy.deepcopy(a.arguments),"requestor":a.requestor} for a in crit.actions]
        env=env_ctor(); mutating=[i for i,a in enumerate(actions) if env._is_mutating_tool(a["name"])]
        if not mutating: continue
        gold_hash,gold_obs,gold_err=P.replay(env_ctor,actions)
        if gold_err: continue
        pool=P.scalars(gold_obs)+P.scalars([a["arguments"] for a in actions])
        injected=None
        for step in rng.sample(mutating,len(mutating)):
            slots=list(P.arg_slots(actions[step]["arguments"])); rng.shuffle(slots)
            for key,index,value in slots:
                cands=[c for c in P.candidate_values(pool,value,key) if P.shape(c)==P.shape(value)][:8]
                for cand in cands:
                    failed=P.apply_edit(actions,step,key,index,cand)
                    h,obs,err=P.replay(env_ctor,failed)
                    if h!=gold_hash and err==0:
                        injected=(step,failed); break
                if injected: break
            if injected: break
        if not injected: continue
        step,failed=injected
        trace="\n".join(f"Step {i}: {a['name']}({json.dumps(a['arguments'])})" for i,a in enumerate(failed))
        try: req=task.user_scenario.instructions.reason_for_call
        except Exception: req=""
        prompt=f"""A customer service agent executed these tool calls and the task FAILED.
User request: {req}
{trace}
Exactly one step has a wrong argument value. Which step number is wrong?
Reply with only the step number."""
        out=llm.create_chat_completion([{"role":"user","content":prompt}],max_tokens=10,temperature=0)
        text=out["choices"][0]["message"]["content"].strip()
        m=re.search(r"\d+",text); pred=int(m.group()) if m else -1
        rows.append({"task_id":str(task.id),"injected_step":step,"pred":pred,"correct":pred==step,"raw":text})
        done+=1; print(task.id,"injected",step,"pred",pred,flush=True)
out={"n":len(rows),"proposal_accuracy":round(sum(r["correct"] for r in rows)/max(len(rows),1),4),
"model":"Qwen2.5-1.5B-Instruct Q4","model_calls_per_failure":1,"wall_seconds":round(time.time()-t0,1),"rows":rows}
print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
json.dump(out,open(os.path.expanduser("~/workspace/xai-next-paper/experiments/proposal_judge_results.json"),"w"),indent=2)
