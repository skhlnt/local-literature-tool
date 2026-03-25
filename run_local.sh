#!/bin/bash
#
# run_local.sh: Main execution script for the literature tool.
#
# This script activates the correct micromamba environment and
# runs the main Python application.
#

set -e

# --- Configuration ---
ENV_NAME="literature-tool"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN_SCRIPT="$SCRIPT_DIR/main.py" # We will create this file next

# --- Micromamba Check ---
if ! command -v micromamba &> /dev/null
then
    echo "Error: micromamba is not installed or not in your PATH."
    echo "Please run the setup.sh script first."
    exit 1
fi

# --- Execution ---
echo "Activating environment '$ENV_NAME' and running the tool..."
cd "$SCRIPT_DIR"

# Execute the main python script within the micromamba environment
micromamba run -n "$ENV_NAME" python "$MAIN_SCRIPT"

echo "✅ Tool execution finished."
