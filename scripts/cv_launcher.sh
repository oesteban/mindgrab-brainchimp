#!/bin/bash

mkdir -p scripts/outputs

# test1
crop=128
epoch=15
frozen=3
lr=1e-3
decay=1e-4
run=cv_"$crop"_"$epoch"_"$frozen"_"$lr"_"$decay"
sbatch --job-name="$run" scripts/cv.sh "$crop" "$epoch" "$frozen" "$lr" "$decay" "$run"

# test2
crop=128
epoch=3
frozen=20
lr=1e-3
decay=1e-4
run=cv_"$crop"_"$epoch"_"$frozen"_"$lr"_"$decay"
sbatch --job-name="$run" scripts/cv.sh "$crop" "$epoch" "$frozen" "$lr" "$decay" "$run"
