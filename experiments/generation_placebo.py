"""Generation family placebo invariance test for paper 2.

Regenerates the same 57 injected failures as pilot 1a v7 (same seed and
procedure), takes a stratified subset (first 8 retail, first 4 airline),
and runs the boundary search twice per failure: once on the failed
trajectory and once with an irrelevant calculate step appended. Reports
whether the localized step (first flipping step) changes.
"""
import copy, json, os, random, statistics, sys, time
sys.path.insert(0, os.path.expanduser("~/workspace/xai-trajectory-boundary/experiments"))
os.chdir(os.path.expanduser("~/workspace/xai-trajectory-boundary"))
import pilot_tau2 as P


def collect_failures():
    rng = random.Random(P.SEED)
    failures = []
    for domain, (env_ctor, get_tasks) in P.DOMAINS.items():
        tasks = get_tasks(); rng.shuffle(tasks)
        for task in tasks:
            crit = task.evaluation_criteria
            if not crit or not crit.actions or not (2 <= len(crit.actions) <= 8):
                continue
            if task.initial_state is not None:
                continue
            actions = [{"name": a.name, "arguments": copy.deepcopy(a.arguments),
                        "requestor": a.requestor} for a in crit.actions]
            env = env_ctor()
            mutating = [i for i, a in enumerate(actions) if env._is_mutating_tool(a["name"])]
            if not mutating:
                continue
            gold_hash, gold_obs, gold_err = P.replay(env_ctor, actions)
            if gold_err:
                continue
            pool = P.scalars(gold_obs) + P.scalars([a["arguments"] for a in actions])
            injected = None
            for step in rng.sample(mutating, len(mutating)):
                slots = list(P.arg_slots(actions[step]["arguments"])); rng.shuffle(slots)
                for key, index, value in slots:
                    cands = [c for c in P.candidate_values(pool, value, key)
                             if P.shape(c) == P.shape(value)][:8]
                    for cand in cands:
                        failed = P.apply_edit(actions, step, key, index, cand)
                        h, obs, err = P.replay(env_ctor, failed)
                        if h != gold_hash and err == 0:
                            injected = (step, failed, obs); break
                    if injected:
                        break
                if injected:
                    break
            if not injected:
                continue
            step, failed, obs = injected
            failures.append({"domain": domain, "task": task, "task_id": str(task.id),
                             "injected_step": step, "failed": failed, "obs": obs,
                             "gold_hash": gold_hash})
    return failures


def localized(domain, actions, gold_hash, pool):
    flip_steps, edits, best = P.explain(domain, actions, gold_hash, pool)
    return (flip_steps[0] if flip_steps else None), flip_steps, edits, best


def main():
    t0 = time.time()
    failures = collect_failures()
    subset = ([f for f in failures if f["domain"] == "retail"][:8]
              + [f for f in failures if f["domain"] == "airline"][:4])
    rows = []
    for f in subset:
        domain = f["domain"]; env_ctor = P.DOMAINS[domain][0]
        pool = P.expand_pool(env_ctor,
                             P.scalars(f["obs"]) + P.scalars([a["arguments"] for a in f["failed"]]),
                             f["task"])
        base, base_flips, base_edits, _ = localized(domain, f["failed"], f["gold_hash"], pool)
        placebo = f["failed"] + [{"name": "calculate",
                                   "arguments": {"expression": "12345+67890"},
                                   "requestor": "assistant"}]
        _, pobs, _ = P.replay(env_ctor, placebo)
        ppool = P.expand_pool(env_ctor,
                              P.scalars(pobs) + P.scalars([a["arguments"] for a in placebo]),
                              f["task"])
        pp, pflips, pedits, _ = localized(domain, placebo, f["gold_hash"], ppool)
        rows.append({"domain": domain, "task_id": f["task_id"],
                     "injected_step": f["injected_step"],
                     "base_pred": base, "placebo_pred": pp,
                     "base_flip_steps": base_flips, "placebo_flip_steps": pflips,
                     "changed": pp != base,
                     "base_replays": base_edits, "placebo_replays": pedits})
        print(domain, f["task_id"], "injected", f["injected_step"],
              "base", base, "placebo", pp, "changed", pp != base, flush=True)
    n = len(rows)
    out = {"n": n,
           "subset": "first 8 retail and first 4 airline of the 57 injected failures",
           "placebo": "appended calculate step, expression 12345+67890",
           "changed_rate": round(sum(r["changed"] for r in rows) / n, 4),
           "base_accuracy": round(sum(r["base_pred"] == r["injected_step"] for r in rows) / n, 4),
           "placebo_accuracy": round(sum(r["placebo_pred"] == r["injected_step"] for r in rows) / n, 4),
           "mean_base_replays": round(statistics.mean(r["base_replays"] for r in rows), 1),
           "mean_placebo_replays": round(statistics.mean(r["placebo_replays"] for r in rows), 1),
           "mean_replays": round(statistics.mean(
               [r["base_replays"] for r in rows] + [r["placebo_replays"] for r in rows]), 1),
           "wall_seconds": round(time.time() - t0, 1),
           "rows": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    with open(os.path.expanduser(
            "~/workspace/xai-next-paper/experiments/generation_placebo_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
