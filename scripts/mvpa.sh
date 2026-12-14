#!/usr/bin/env bash
# For running only the decoding analysis

subjects=("0188" "0189" "0190" "0191" "0192" "0193" "0194" "0195") #

# If a subject is provided, override the list
if [ "$#" -eq 1 ]; then 
subjects=("$1")
elif [ "$#" -gt 1 ]; then
echo "Usage: $0 [subject]"
exit 1
fi

# Path to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


for subject in "${subjects[@]}"; do
    echo "========================================"
    echo "Running mvpa for subject: ${subject}"
    echo "========================================"

    python "${SCRIPT_DIR}/08_MVPA.py"  --subject "${subject}"

done
