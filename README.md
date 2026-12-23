# Rotation test: do LLM hidden states for odorant names line up with smell spaces?

Research code for one question: if you take a frozen language model's hidden state for a molecule's name, can a single rotation plus a scale map it onto a smell space well enough to pick out the right molecule? We use two smell spaces: the OpenPOM embedding and an Isomap of human odor labels. We also check whether any alignment survives once the name-spelling shortcut is controlled for.

Status: stage 1 (Qwen2.5 1.5B pilot) is done. Stage 2 (scaling ladder) is done for the 0.5B to 7B models; the 14B run is pending.

## Layout

- `src/`: current (v2) pipeline. Stage scripts are prefixed `s0_` (data and targets), `s1_` to `s1f_` (features, evaluation, statistics), `s2_` (scaling ladder). Test files are `test_*.py` plus the self-test in `s1_procrustes.py`.
- `src_v1/`: frozen v1 code, kept so that the v1 results can be reproduced.
- `docs/`: stage specs, `PROTOCOL_v2.md` (the evaluation protocol), and implementation plans.
- `results/`: summaries and reports (`results/v2/` is current; `results/v2/s1f_conclusions.md` has the latest conclusions).

## Not included

`data/` is not included. That covers the raw and processed datasets, model weights, and extracted hidden-state features. Neither are logs, per-query CSV/parquet outputs, or figures. The scripts expect them under `data/` at the repository root.

## Running

Python 3 with three virtual environments: `.venv-llm` (torch, transformers, scikit-learn, pandas, pyarrow), `.venv-pom` (OpenPOM targets) and `.venv-mlx` (MLX 4-bit extraction, stage 2 only). Run the scripts with `-I`, e.g. `.venv-llm/bin/python -I src/test_s1f.py`.

Stage 2 (the scaling ladder) is run end to end by `scripts/s2_ladder.sh`; its MLX environment (`.venv-mlx`) is pinned in `requirements-mlx.txt`.
