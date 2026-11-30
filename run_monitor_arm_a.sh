#!/usr/bin/env bash
# 1. baseline with fixes, fresh state
python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 --topN 40 --tag fix1

# 2. alpha sweep — the test that decides whether Layer 1 learns anything
for a in 100 300 1000 3000; do
  python -m src.monitor_arm_a --once --no-download --mode A1 --K 18 --n-quota 2 \
      --topN 40 --alpha $a --tag a$a
done