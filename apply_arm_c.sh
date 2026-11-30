#!/usr/bin/env bash

python apply_arm_c_bundle.py

# 1. THE GATING TEST — does a stable non-null window exist at all?
python window_structure_test.py

# 2. Arm C backtest (~20-30 min, checkpointed every 500)
caffeinate -i python -m src.monitor_arm_c --once --no-download --tag c1

# 3. Report
python report_arm_c.py --tag c1 --K 18