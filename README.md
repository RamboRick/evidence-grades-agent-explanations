# Evidence Grades for Agent Failure Explanations: Scoring, Proposal, and Replay Verified Generation

Fanghao Song and Chang Liu, Ohio University.

When an LLM agent fails, several methods now claim to explain which step caused the failure. Some score each step and report the highest scoring one. Some ask a language model to propose a repair. Others generate candidate repairs and test them by replaying the execution in the environment. These explanations look similar in a report, but they rest on very different evidence. This paper audits the three families on the same failed trajectories, with the same success test and the same budget, and grades each explanation by what stands behind it: assertion, score, proposal, or replay verified flip. We measure localization accuracy, whether the explanation can be verified by one replay, stress test sensitivity, and the cost of producing it.

## Repository layout

- `paper/main.tex` and `paper/references.bib`: the paper draft (Springer LNCS format).
- `experiments/`: pilot audit scripts and their result files.
  - `audit_pilot.py`: scoring family versus generation on 57 injected tau-bench failures.
  - `proposal_judge.py`: proposal family with a small local judge model on 20 cases.
  - `stress_test.py`: placebo edit and argument rename stress tests.
  - `whowhen_scoring.py`: TF-IDF scoring on the Who&When failure dataset.
  - `*_results.json` and `subagent_alt_dataset.json`: recorded pilot results, including an AgentRx subset run.

Third-party code and data cloned for local comparison (Who&When, VERDICT) lived in a local `vendor/` folder during development. That folder is not part of this repository and is excluded by `.gitignore`. Get those projects from their own repositories if you need them.

## Reproducing the pilot experiments

The pilot scripts assume the companion repository
[trajectory-neighborhood-boundary](https://github.com/RamboRick/trajectory-neighborhood-boundary)
is checked out next to this one, since the generation family and the injected
failure procedure come from there. The proposal judge uses a small local
Qwen2.5-1.5B-Instruct model through llama-cpp-python. Model files are not
included in this repository. The Who&When scoring script reads the public
Who&When dataset from its official repository.

These are pilot results on small samples, reported as such in the paper.
They are not final benchmark numbers.

## Citation

Citation details will be added once the paper is published. For now:

```bibtex
@misc{song2026evidencegrades,
  author = {Song, Fanghao and Liu, Chang},
  title = {Evidence Grades for Agent Failure Explanations: Scoring, Proposal, and Replay Verified Generation},
  year = {2026},
  note = {Manuscript in preparation}
}
```

## License

MIT. See [LICENSE](LICENSE).
