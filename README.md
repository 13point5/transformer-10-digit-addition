# transformer-10-digit-addition

Experiments for finding the smallest transformer that can perform 10-digit addition.

## Local setup (`uv`)

```bash
uv sync
```

If your machine defaults to Python 3.13, `uv` will create an environment with Python 3.11/3.12 automatically (as constrained in `pyproject.toml`).

## Run v1

Train/search:

```bash
uv run python experiments/v1/run_search.py
```

Generate the HTML report from results:

```bash
uv run python experiments/v1/generate_report.py
```

Outputs:

- `experiments/v1/results/*.json`
- `experiments/v1/report.html`
