#!/usr/bin/env bash

SCRIPT="TO_CRL.py"
mkdir -p logs

# Launch jobs varying n parameter - run sequentially by n value
for n in 3 5 7 9; do
  echo "Starting all reps for n=$n"
  for rep in {1..3}; do
    echo "Launching n=$n rep=$rep"
    python "$SCRIPT" --rep "$rep" --n "$n" --d 10 > "logs/n_${n}_rep_${rep}.log" 2>&1 &
  done
  # Wait for all reps of current n value to complete before moving to next n
  wait
  echo "Completed all reps for n=$n"
done

echo "All n variation reps completed." 