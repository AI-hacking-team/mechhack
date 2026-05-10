# Template for environment setup. Copy to env.sh on your pod and fill in:
#
#   cp env.example.sh /scratch/team/env.sh
#   chmod 600 /scratch/team/env.sh
#   nano /scratch/team/env.sh  # paste your AIaaS key
#   echo 'source /scratch/team/env.sh' >> ~/.bashrc
#
# Get your AIaaS key at: https://portal.rcp.epfl.ch/aiaas/keys

# REQUIRED: AIaaS key from RCP portal — used by editor + judge LLMs
export AIAAS_KEY="sk--YOUR_KEY_HERE"

# Some downstream tools read this name instead
export ANTHROPIC_AUTH_TOKEN="$AIAAS_KEY"

# Path the resolver in extract_residuals.py looks at first.
# Point this at a directory containing case-correct symlinks to /data/<model-name>:
#   mkdir -p /scratch/team/models
#   ln -sfn /data/Gemma-4-31B-it /scratch/team/models/gemma-4-31B-it
#   ln -sfn /data/Qwen3.6-27B    /scratch/team/models/Qwen3.6-27B
export HACKATHON_MODELS_DIR=/scratch/team/models

# Helps PyTorch's allocator avoid fragmentation on long-prompt forwards
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
