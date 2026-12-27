# Contributing

Use a focused branch and pull request. Describe the problem, proposed change, reproduction steps, tests and trade-offs. Follow README setup and use synthetic inputs; no paid services or real customer data are required.

Run `python -m unittest discover -s tests -v` after installing dependencies as documented. For benchmark changes, report hardware, versions, workload, warmup, sample count and limitations. Do not overwrite measured reference values without reproducing them and explaining the change. Prefer deterministic correctness gates to timing assertions on shared CI runners.

Keep changes scoped and update docs for behavior/API changes. Do not commit generated secrets or large model artifacts. Report vulnerabilities privately per [SECURITY.md](SECURITY.md). Contributions are under the repository's Apache-2.0 license.
