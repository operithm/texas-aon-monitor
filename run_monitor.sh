#!/bin/bash
# run_monitor.sh

# Get the project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Add project root to Python path
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# Run the monitor
python "${PROJECT_ROOT}/src/monitor.py"