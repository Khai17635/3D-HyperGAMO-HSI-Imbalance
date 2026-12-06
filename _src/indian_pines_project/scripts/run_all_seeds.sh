#!/usr/bin/env bash
set -euo pipefail

CACHE_PATH="${1:-data/indian_pines_protocol_b.npz}"

for SEED in 42 43 44; do
  python train_baseline.py --cache "$CACHE_PATH" --method cnn --seed "$SEED"
  python train_baseline.py --cache "$CACHE_PATH" --method ros --seed "$SEED"
  python train_baseline.py --cache "$CACHE_PATH" --method class_weight --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant original --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant clock_matched --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant matched_ros --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant random_local --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant v2 --seed "$SEED"
  python train_gan.py --cache "$CACHE_PATH" --variant v3a --seed "$SEED"
done

python summarize_results.py --runs-dir runs --output-dir summary

