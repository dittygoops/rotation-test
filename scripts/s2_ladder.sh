#!/bin/zsh
# Stage 2 ladder run sequence (extract, eval, bridges with --layers-from, compare). Run from anywhere; it cd-s to the repo root.
# Afterwards: .venv-llm/bin/python -I src/s2_report.py (and src/s2_eval.py --bases once, if not already done).
set -e
cd "$(dirname "$0")/.."
L=logs/v2/s2_ladder.out
echo "=== $(date) START ladder" >> $L
.venv-llm/bin/python -I src/s2_extract.py q3b_bf16_mean q3b_rand_bf16_mean >> $L 2>&1
for r in q1p5b_4bit_mean q3b_4bit_mean q7b_4bit_mean; do .venv-mlx/bin/python -I src/s2_extract_mlx.py $r >> $L 2>&1; done
echo "=== $(date) extraction done; free $(df -h . | tail -1 | awk '{print $4}')" >> $L
for r in q0p5b_mean q0p5b_rand_mean q3b_bf16_mean q3b_rand_bf16_mean q1p5b_4bit_mean q3b_4bit_mean q7b_4bit_mean; do
  echo "=== $(date) eval $r" >> $L; .venv-llm/bin/python -I src/s2_eval.py $r >> $L 2>&1; done
.venv-llm/bin/python -I src/s2_eval.py q1p5b_4bit_mean --layers-from base_A_mean --tag bridge >> $L 2>&1
.venv-llm/bin/python -I src/s2_eval.py q3b_4bit_mean --layers-from q3b_bf16_mean --tag bridge >> $L 2>&1
.venv-llm/bin/python -I src/s2_compare.py >> $L 2>&1
echo "=== $(date) LADDER DONE" >> $L
