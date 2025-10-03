#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python main_bca.py   --config configs_vit \
                                            --datasets fgvc/caltech101/stanford_cars/dtd/eurosat/oxford_flowers/food101/oxford_pets/sun397/ucf101 \
                                            --backbone ViT-B/16 \
