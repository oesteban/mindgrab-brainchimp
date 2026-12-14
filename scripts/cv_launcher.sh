#!/bin/bash

mkdir -p scripts/outputs

submit_run() {
    local crop="$1"
    local epochs="$2"
    local frozens="$3"
    local lr="$4"
    local decay="$5"

    local run="cv_crop${crop}_epochs${epochs}_frozens${frozens}_lr${lr}_decay${decay}"

    sbatch --job-name="$run" scripts/cv.sh \
        "$crop" "$epochs" "$frozens" "$lr" "$decay" "$run"
}

for crop in 128 160; do
  for lr in 5e-4 1e-3; do
    for frozens in 10 20; do
      submit_run "$crop" 15 "$frozens" "$lr" 1e-4
    done
  done
done
