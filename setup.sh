#!/bin/bash
#
# setup.sh: One-time setup script for the literature tool.
#
# This script creates a dedicated micromamba environment and installs all
# necessary dependencies. Run this script only once before the first use.
#

set -e # Exit immediately if a command exits with a non-zero status.

# --- Configuration ---
ENV_NAME="literature-tool"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"

# --- Micromamba Check ---
if ! command -v micromamba &> /dev/null
then
    echo "Error: micromamba is not installed or not in your PATH."
    echo "Please install micromamba first."
    echo "See: https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html"
    exit 1
fi

# --- Environment Creation ---
echo "Checking for existing micromamba environment: $ENV_NAME..."

if micromamba env list | grep -q "$ENV_NAME"; then
    echo "Environment '$ENV_NAME' already exists. Skipping creation."
else
    echo "Creating micromamba environment: $ENV_NAME..."
    micromamba create -n "$ENV_NAME" python=3.10 -c conda-forge -y
    echo "Environment created."
fi

# --- Dependency Installation ---
echo "Activating environment and installing dependencies from $REQUIREMENTS_FILE..."

# Activate the environment and install packages
micromamba run -n "$ENV_NAME" pip install --upgrade pip

# Install CPU-only torch first
micromamba run -n "$ENV_NAME" pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the packages
micromamba run -n "$ENV_NAME" pip install -r "$REQUIREMENTS_FILE"

echo ""
echo "✅ Setup complete!"
echo "You can now run the tool using './run_local.sh'"
