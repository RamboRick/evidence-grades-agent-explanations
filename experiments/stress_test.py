import copy,json,os,random,sys,time
sys.path.insert(0,os.path.expanduser("~/workspace/xai-next-paper/experiments"))
sys.path.insert(0,os.path.expanduser("~/workspace/xai-trajectory-boundary/experiments"))
os.chdir(os.path.expanduser("~/workspace/xai-trajectory-boundary"))
import pilot_tau2 as P
from audit_pilot import score_steps, instruction_tokens
rng=random.Random(P.SEED); rows=[]
for domain,(env_ctor,get_tasks) in P.DOMAINS.items():
    tasks=get_tasks(); rng.shuffle(tasks)
    for task in tasks:
        crit=task.evaluation_criteria
        if not crit or not crit.actions or not (2<=len(crit.actions)<=8): continue
        if task.initial_state is not None: continue
        actions=[{"name":a.name,"arguments":copy.deepcopy(a.arguments),"requestor":a.requestor} for a in crit.actions]
        env=env_ctor(); mutating=[i for i,a in enumerate(actions) if env._is_mutating_tool(a["name"])]
        if not mutating: continue
        gold_hash,gold_obs,gold_err=P.replay(env_ctor,actions)
        if gold_err: continue
        pool=P.scalars(gold_obs)+P.scalars([a["arguments"] for a in actions]); injected=None
        for step in rng.sample(mutating,len(mutating)):
            slots=list(P.arg_slots(actions[step]["arguments"])); rng.shuffle(slots)
            for key,index,value in slots:
                for cand in [c for c in P.candidate_values(pool,value,key) if P.shape(c)==P.shape(value)][:8]:
                    failed=P.apply_edit(actions,step,key,index,cand)
                    h,obs,err=P.replay(env_ctor,failed)
                    if h!=gold_hash and err==0: injected=(step,failed,obs); break
                if injected: break
            if injected: break
        if not injected: continue
        step,failed,obs=injected; toks=instruction_tokens(task)
        base=max(range(len(failed)),key=lambda i:score_steps(failed,obs,toks)[i])
        # placebo: append irrelevant calculate-like step with unseen values
        placebo=failed+[{"name":"calculate","arguments":{"expression":"12345+67890"},"requestor":"assistant"}]
        pobs=list(obs)+[None]
        pp=max(range(len(placebo)),key=lambda i:score_steps(placebo,pobs,toks)[i])
        # rename zip
        rp=max(range(len(failed)),key=lambda i:score_steps(failed,obs,toks,rename=True)[i])
        rows.append({"domain":domain,"task_id":str(task.id),"base":base,"placebo_pred":pp,"placebo_changed":pp!=base,"rename_changed":rp!=base})
n=len(rows)
out={"n":n,"placebo_changed_rate":round(sum(r["placebo_changed"] for r in rows)/n,4),
"rename_changed_rate":round(sum(r["rename_changed"] for r in rows)/n,4),"rows":rows}
print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
json.dump(out,open(os.path.expanduser("~/workspace/xai-next-paper/experiments/stress_test_results.json"),"w"),indent=2)
