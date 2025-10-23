#!/usr/bin/env bash

SCRIPT="TO_CRL_hard.py"
mkdir -p logs

# Launch jobs varying d parameter - run sequentially by d value
for d in 5 10 25 50 75 100; do
  echo "Starting all reps for d=$d"
  for rep in {1..3}; do
    echo "Launching d=$d rep=$rep"
    python "$SCRIPT" --rep "$rep" --d "$d" > "logs/hard_d_${d}_rep_${rep}.log" 2>&1 &
  done
  # Wait for all reps of current d value to complete before moving to next d
  wait
  echo "Completed all reps for d=$d"
done

echo "All hard d variation reps completed." 