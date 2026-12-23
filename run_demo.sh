#!/bin/bash
# The whole pipeline on synthetic data. About 25 minutes on a 2-core CPU, no GPU and no dataset needed.
set -e
cd "$(dirname "$0")"
mkdir -p results
python make_demo.py demo_data
python pack.py demo_data demo_packed
python clean.py demo_packed demo_clean
python train.py demo_clean --out results/demo.pt --steps 2400 --batch 4 --R 48 --ch 16 32 48 96
python demo_gif.py demo_data demo_clean --net results/demo.pt --out results
echo "see results/demo.gif and results/demo_maps.png"
