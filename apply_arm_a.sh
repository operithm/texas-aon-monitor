#!/usr/bin/env bash

cd /Users/oliver.chen/PycharmProjects/texas-aon-monitor
python apply_arm_a_bundle.py --dry-run    # preview
python apply_arm_a_bundle.py              # apply
git diff                                  # review what changed