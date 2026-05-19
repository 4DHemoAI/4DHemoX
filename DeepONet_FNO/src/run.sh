#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0

# python -u train_auto.py \
# --batch_size 1 \
# --data_name blood/case_cca.json \
# --model fno3d

python -u train_auto.py \
--channel 0 \
--batch_size 1 \
--data_name blood/time_va.json \
--model auto_deeponet_3d