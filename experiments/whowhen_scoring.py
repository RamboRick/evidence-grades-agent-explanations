import json,glob,math,re,os
from collections import Counter
def toks(s): return re.findall(r"[a-z0-9]+",s.lower())
def tfidf_rank(docs,query):
    N=len(docs); df=Counter()
    for d in docs:
        for w in set(toks(d)): df[w]+=1
    def vec(s):
        c=Counter(toks(s)); return {w:(1+math.log(n))*math.log((N+1)/(df.get(w,0)+1)) for w,n in c.items()}
    q=vec(query); qn=math.sqrt(sum(v*v for v in q.values())) or 1
    scores=[]
    for d in docs:
        v=vec(d); vn=math.sqrt(sum(x*x for x in v.values())) or 1
        scores.append(sum(q.get(w,0)*x for w,x in v.items())/(qn*vn))
    return max(range(len(docs)),key=lambda i:scores[i])
rows=[]
for split in ["Hand-Crafted","Algorithm-Generated"]:
    for f in sorted(glob.glob(f'/home/hatch/workspace/xai-next-paper/vendor/whowhen/Who&When/{split}/*.json')):
        d=json.load(open(f)); hist=d["history"]
        docs=[h.get("content","") for h in hist]
        try: gold=int(d["mistake_step"])
        except: continue
        pred_reason=tfidf_rank(docs,d.get("mistake_reason",""))
        pred_q=tfidf_rank(docs,d.get("question","")+" "+d.get("ground_truth",""))
        rows.append({"split":split,"n_steps":len(docs),"gold":gold,
                     "reason_correct":pred_reason==gold,"question_correct":pred_q==gold})
n=len(rows)
out={"n":n,"scoring_with_reason_accuracy":round(sum(r["reason_correct"] for r in rows)/n,4),
"scoring_question_only_accuracy":round(sum(r["question_correct"] for r in rows)/n,4),
"random_baseline":round(sum(1/r["n_steps"] for r in rows)/n,4),"rows":rows}
print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
json.dump(out,open(os.path.expanduser("~/workspace/xai-next-paper/experiments/whowhen_scoring_results.json"),"w"),indent=2)
