#!/usr/bin/env bash

SCRIPT="TO_CRL_hard.py"
mkdir -p logs

# Launch all 20 jobs in background
for rep in {1..5}; do
  echo "Launching rep=$rep"
  python "$SCRIPT" --rep "$rep" > "logs/rep_${rep}.log" 2>&1 &
done

# Wait for all of them to finish
wait
echo "All reps completed."