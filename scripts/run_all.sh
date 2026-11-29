#!/bin/bash
set -e
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
SUBS="1 2 3 4 5 6 7 8 9 10"

python -m data.preprocess --subs 1,2,3,4,5,6,7,8,9,10

for s in $SUBS; do
  python train.py --sub $s --stream proj --save_emb
  python train.py --sub $s --stream atm --save_emb
  python train.py --sub $s --stream nice --save_emb
  python train.py --sub $s --stream proj --layers 11 --tag rpa_l11 --save_emb
done
python analysis/retrieval.py --compare "proj,rpa_l11;atm,proj"

for s in $SUBS; do
  python train.py --sub $s --stream proj --seeds 0 --tag proj_gallery --gallery
  python train.py --sub $s --stream atm --seeds 0 --tag atm_gallery --gallery
  python reconstruct.py fit --sub $s --tags proj_gallery,atm_gallery
done

python reconstruct.py fit --sub 8 --tags proj_gallery --name anchor_proj
python reconstruct.py validate --sub 8 --tags proj_gallery --name anchor_proj --what guidance
python reconstruct.py validate --sub 8 --tags proj_gallery,atm_gallery --what strength

for s in $SUBS; do
  ss=$(printf %02d $s)
  python reconstruct.py generate --sub $s
  for k in avg single; do
    python analysis/metrics.py --dir outputs/recon/img_anchor_s90_sub$ss/$k --gt data/images/gt_test224 \
      --out results/reconstruction/final/sub${ss}_$k.json
  done
done
python reconstruct.py generate --sub 8 --strength 1
python reconstruct.py control --sub 8

python analysis/signal_quality.py
python analysis/channel_time.py
python make_figures.py teaser
python make_figures.py qual
python make_figures.py fail
