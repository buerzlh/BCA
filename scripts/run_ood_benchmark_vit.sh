#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python main_bca.py   --config configs_vit \
                                            --datasets I/A/V/R/S \
                                            --backbone ViT-B/16 \
                                            # --coop