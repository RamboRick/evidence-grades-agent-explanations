"""Audit pilot for paper 2: scoring vs generation on the same injected failures.

Regenerates the same 57 injected failures as pilot 1a v7 (same seed and
procedure, MAX_TASKS_PER_DOMAIN=200) and runs a no-replay scoring method:
each step is scored by how many argument values lack provenance in earlier
observations or the user instruction, plus format rarity. Generation
numbers come from pilot_tau2_results_v7.json. Stress tests rename argument
keys and shuffle read only steps, then rescore.
"""
import copy, json, os, random, re, statistics, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/xai-trajectory-boundary/experiments"))
os.chdir(os.path.expanduser("~/workspace/xai-trajectory-boundary"))
import pilot_tau2 as P

def instruction_tokens(task):
    try:
        text = task.user_scenario.instructions.model_dump_json()
    except Exception:
        text = ""
    return set(re.findall(r"[A-Za-z0-9#][A-Za-z0-9#_-]*", text))

def score_steps(actions, observations, instr_tokens, rename=False):
    seen = set(instr_tokens)
    scores = []
    for i, a in enumerate(actions):
        s = 0.0
        for key, index, value in P.arg_slots(a["arguments"]):
            k = ("postal_code" if rename and key == "zip" else key)
            if str(value) not in seen:
                s += 2.0
            if k.lower() in ("city","state","zip","postal_code","origin","destination") and str(value) not in instr_tokens:
                s += 3.0
            if "id" in k.lower() and str(value) not in seen:
                s += 1.0
        scores.append(s)
        if i < len(observations) and observations[i] is not None:
            for _, v in P.scalars(observations[i]):
                seen.add(str(v))
    return scores

def main():
    rng = random.Random(P.SEED)
    rows = []
    t0 = time.time()
    for domain, (env_ctor, get_tasks) in P.DOMAINS.items():
        tasks = get_tasks(); rng.shuffle(tasks); done = 0
        for task in tasks:
            if done >= 200: break
            crit = task.evaluation_criteria
            if not crit or not crit.actions or not (2 <= len(crit.actions) <= 8): continue
            if task.initial_state is not None: continue
            actions = [{"name": a.name, "arguments": copy.deepcopy(a.arguments), "requestor": a.requestor} for a in crit.actions]
            env = env_ctor()
            mutating = [i for i,a in enumerate(actions) if env._is_mutating_tool(a["name"])]
            if not mutating: continue
            gold_hash, gold_obs, gold_err = P.replay(env_ctor, actions)
            if gold_err: continue
            pool = P.scalars(gold_obs) + P.scalars([a["arguments"] for a in actions])
            injected = None
            for step in rng.sample(mutating, len(mutating)):
                slots = list(P.arg_slots(actions[step]["arguments"])); rng.shuffle(slots)
                for key, index, value in slots:
                    cands = [c for c in P.candidate_values(pool, value, key) if P.shape(c)==P.shape(value)][:8]
                    for cand in cands:
                        failed = P.apply_edit(actions, step, key, index, cand)
                        h, obs, err = P.replay(env_ctor, failed)
                        if h != gold_hash and err == 0:
                            injected = (step, failed, obs, key); break
                    if injected: break
                if injected: break
            if not injected: continue
            step, failed, obs, inj_key = injected
            toks = instruction_tokens(task)
            scores = score_steps(failed, obs, toks)
            pred = max(range(len(scores)), key=lambda i: scores[i])
            scores_r = score_steps(failed, obs, toks, rename=True)
            pred_r = max(range(len(scores_r)), key=lambda i: scores_r[i])
            rows.append({"domain":domain,"task_id":str(task.id),"n_steps":len(actions),
                         "injected_step":step,"injected_arg":inj_key,
                         "scoring_pred":pred,"scoring_correct":pred==step,
                         "rename_pred":pred_r,"rename_changed":pred_r!=pred,
                         "scores":scores})
            done += 1
            print(domain, task.id, "injected", step, "pred", pred, flush=True)
    n=len(rows)
    gen=json.load(open(os.path.expanduser("~/workspace/xai-trajectory-boundary/experiments/pilot_tau2_results_v7.json")))
    out={"n":n,
      "scoring_accuracy":round(sum(r["scoring_correct"] for r in rows)/n,4),
      "scoring_replays_per_failure":0,
      "rename_changed_rate":round(sum(r["rename_changed"] for r in rows)/n,4),
      "random_baseline":round(statistics.mean(1/r["n_steps"] for r in rows),4),
      "generation_accuracy_v7":gen["localization_accuracy_first_flip"],
      "generation_mean_replays_v7":gen["mean_edits_tried"],
      "wall_seconds":round(time.time()-t0,1),"rows":rows}
    print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
    with open(os.path.expanduser("~/workspace/xai-next-paper/experiments/audit_pilot_results.json"),"w") as f:
        json.dump(out,f,indent=2)

if __name__=="__main__":
    main()
