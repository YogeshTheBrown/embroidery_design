#!/bin/bash

# Background Training Script with Resource Limits

# 1. Configuration
# ----------------
# Memory Limit (in KB). 16GB = 16 * 1024 * 1024 = 16777216 KB
MEM_LIMIT_KB=16777216

# CPU Cores to use. 
# You have 24 cores. 60% is ~14 cores.
# We will use cores 0-13.
CPU_CORES="0-13"

# Log file
LOG_FILE="training.log"

# 2. Check for WandB API Key
# --------------------------
if [ -z "$WANDB_API_KEY" ]; then
    echo "Error: WANDB_API_KEY environment variable is not set."
    echo "Please export your key before running this script:"
    echo "export WANDB_API_KEY='your_key_here'"
    exit 1
fi

# 3. Set Resource Limits
# ----------------------
# Set virtual memory limit (soft limit)
ulimit -S -v $MEM_LIMIT_KB

echo "Starting training in background..."
echo "CPU Affinity: Cores $CPU_CORES"
echo "Memory Limit: $((MEM_LIMIT_KB/1024/1024)) GB"
echo "Logs: $LOG_FILE"

# 4. Run Training
# ---------------
# taskset -c $CPU_CORES: Pin process to specific cores
# nice -n 10: Lower priority (higher nice value) to be polite to other users
# nohup: Keep running after terminal closes
# & : Run in background

nohup taskset -c $CPU_CORES nice -n 10 /home/yogesh/Documents/LLM_from_scratch/llm_env/.venv/bin/python scripts/train_full.py --wandb --epochs 50 > $LOG_FILE 2>&1 &

PID=$!
echo "Training started with PID: $PID"
echo "You can monitor progress with: tail -f $LOG_FILE"
