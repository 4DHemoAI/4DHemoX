#!/usr/bin/env bash


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/case_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/case_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/case_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/case_cca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/case_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/case_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/case_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/case_eca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/case_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/case_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/case_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/case_ica.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/case_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/case_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/case_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/case_va.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/time_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/time_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/time_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/time_cca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/time_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/time_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/time_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/time_eca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/time_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/time_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/time_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/time_ica.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/time_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/time_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/time_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/time_va.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/cross_geometry_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/cross_geometry_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/cross_geometry_cca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/cross_geometry_cca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/cross_geometry_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/cross_geometry_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/cross_geometry_eca.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/cross_geometry_eca.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/cross_geometry_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/cross_geometry_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/cross_geometry_va.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/cross_geometry_va.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 0 \
--batch_size 30 \
--data_name blood/cross_geometry_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 1 \
--batch_size 30 \
--data_name blood/cross_geometry_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 2 \
--batch_size 30 \
--data_name blood/cross_geometry_ica.json \
--model auto_deeponet_3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--channel 3 \
--batch_size 30 \
--data_name blood/cross_geometry_ica.json \
--model auto_deeponet_3d --mode test


CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--batch_size 10 \
--data_name blood/case_eca.json \
--model fno3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--batch_size 10 \
--data_name blood/case_ica.json \
--model fno3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--batch_size 10 \
--data_name blood/case_va.json \
--model fno3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--batch_size 10 \
--data_name blood/time_eca.json \
--model fno3d --mode test

CUDA_VISIBLE_DEVICES=2 python -u train_auto.py \
--batch_size 10 \
--data_name blood/time_va.json \
--model fno3d --mode test
