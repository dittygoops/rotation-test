#!/bin/zsh
# Stage 2: the complete run sequence, in run order (extract, eval, bridges with --layers-from, compare, report). Run from anywhere; it cd-s to the repo root.
# Extractors skip any run whose files already exist, but every s2_eval.py call has no skip: a re-run re-evaluates all runs and rewrites every per-query parquet and s2_best_layers.json (slow). To add only the 14B, run just its section 6 block. The MLX environment is pinned in requirements-mlx.txt.
# base_A_mean and rand_A_mean (1.5B fp32) come from stage 1 and are not re-extracted here.
set -e
cd "$(dirname "$0")/.."
L=logs/v2/s2_ladder.out
echo "=== $(date) START ladder" >> $L

# 1. extraction, torch (MPS)
.venv-llm/bin/python -I src/s2_extract.py q0p5b_mean q0p5b_rand_mean >> $L 2>&1
.venv-llm/bin/python -I src/s2_extract.py q1p5b_bf16_mean >> $L 2>&1
.venv-llm/bin/python -I src/s2_extract.py q3b_bf16_mean q3b_rand_bf16_mean >> $L 2>&1
# 2. extraction, MLX 4-bit
for r in q1p5b_4bit_mean q3b_4bit_mean q7b_4bit_mean; do .venv-mlx/bin/python -I src/s2_extract_mlx.py $r >> $L 2>&1; done
echo "=== $(date) extraction done; free $(df -h . | tail -1 | awk '{print $4}')" >> $L

# 3. baselines (letters_name, chem_fp), then every per-run eval (each run at its own struct_s0-chosen layers)
.venv-llm/bin/python -I src/s2_eval.py --bases >> $L 2>&1
for r in q0p5b_mean q0p5b_rand_mean base_A_mean rand_A_mean q1p5b_bf16_mean q3b_bf16_mean q3b_rand_bf16_mean q1p5b_4bit_mean q3b_4bit_mean q7b_4bit_mean; do
  echo "=== $(date) eval $r" >> $L; .venv-llm/bin/python -I src/s2_eval.py $r >> $L 2>&1; done

# 4. precision bridges: candidate evaluated at the reference's best layers
.venv-llm/bin/python -I src/s2_eval.py q1p5b_bf16_mean --layers-from base_A_mean --tag bridge >> $L 2>&1
.venv-llm/bin/python -I src/s2_eval.py q1p5b_4bit_mean --layers-from base_A_mean --tag bridge >> $L 2>&1
.venv-llm/bin/python -I src/s2_eval.py q3b_4bit_mean --layers-from q3b_bf16_mean --tag bridge >> $L 2>&1

# 5. precision report and conclusions
.venv-llm/bin/python -I src/s2_compare.py >> $L 2>&1
.venv-llm/bin/python -I src/s2_report.py >> $L 2>&1
echo "=== $(date) LADDER DONE" >> $L

# 6. 14B (4-bit), after the steps above. Not run by default; uncomment to run.
# The 14B snapshot is not on disk. One-time download, done by hand and not by this script: fetch mlx-community/Qwen2.5-14B-4bit at the
# revision pinned in src/common_s2.py (RUNS["q14b_4bit_mean"]) into the local Hugging Face cache (HF_HOME=data/hf_cache). It needs several GB of
# free disk; the extractor refuses to start without room for the features (about 2.5 GB at float16) plus a reserve.
# .venv-mlx/bin/python -I src/test_s2_mlx.py >> $L 2>&1
# .venv-mlx/bin/python -I src/s2_extract_mlx.py q14b_4bit_mean >> $L 2>&1
# .venv-llm/bin/python -I src/s2_eval.py q14b_4bit_mean >> $L 2>&1
# .venv-llm/bin/python -I src/s2_compare.py >> $L 2>&1
# .venv-llm/bin/python -I src/s2_report.py >> $L 2>&1
# echo "=== $(date) 14B DONE" >> $L
