#!/bin/bash
# bash run_coma.sh ROOT       ROOT/<subject>/<expression>/*.obj, whole CoMA sequences registered to one topology
# Trains on the first 18 frames with the five subject splits of the paper, tests on people that were left out.
# About 4 hours on an RTX 4080 SUPER class GPU, half of it for the hidden-expression check.
set -e
W=${WORK:-results/coma}; mkdir -p "$W/results"
FOLDS=${FOLDS:-"subject1,subject2 subject3,subject4 subject5,subject6 subject7,subject8,subject9 subject10,subject11,subject12"}
HIDE=${HIDE:-"bareteeth,cheeks_in,eyebrow high_smile,lips_back,lips_up mouth_down,mouth_extreme,mouth_middle mouth_open,mouth_side,mouth_up bareteeth,lips_up,mouth_side"}
F=($FOLDS); H=($HIDE); TRAIN="$W/clean --detrend 1.5 --motions $W/fields.npz --steps ${STEPS:-6000} $EXTRA"
python pack.py "$1" "$W/full" --head 40 --step 4                       # all early frames, every 4th later one
python prep_early.py "$W/full" "$W/early" --frames 18
python clean.py "$W/early" "$W/clean" --keep_motion
python make_fields.py "$W/full" "$W/clean" "$W/fields.npz"
nets=(); hid=()
for k in "${!F[@]}"; do
  i=$((k + 1)); seen=$(python -c "import json,sys; print(','.join(sorted({s['subject'] for s in json.load(open(sys.argv[1]))['sequences']} - set(sys.argv[2].split(',')))))" "$W/clean/index.json" "${F[$k]}")
  python train.py $TRAIN --test "${F[$k]}" --out "$W/results/fold_$i.pt"
  python evaluate.py "$W/clean" --net "$W/results/fold_$i.pt" --detrend 1.5 --shuffles 1 --json "$W/results/a_new_$i.json" --fig "$W/results/a_new_$i.png"
  python evaluate.py "$W/clean" --net "$W/results/fold_$i.pt" --detrend 1.5 --shuffles 1 --json "$W/results/a_seen_$i.json" --fig "$W/results/a_seen_$i.png" --test "$seen"
  python train.py $TRAIN --test "${F[$k]}" --skip_expr "${H[$k]}" --out "$W/results/hidden_$i.pt"
  nets+=("$W/results/fold_$i.pt"); hid+=("$W/results/hidden_$i.pt")
done
python -c "import json,sys; f, h = sys.argv[2].split(), sys.argv[3].split(); json.dump({u: e.split(',') for g, e in zip(f, h) for u in g.split(',')}, open(sys.argv[1], 'w'))" "$W/results/hidden.json" "$FOLDS" "$HIDE"
python evaluate_later.py "$W/full" "$W/clean" --nets "${nets[@]}" --json "$W/results/later_coma.json" --fig "$W/results/later.png"
python evaluate_later.py "$W/full" "$W/clean" --nets "${hid[@]}" --json "$W/results/later_hidden.json"
python coma_tables.py "$W/results"
