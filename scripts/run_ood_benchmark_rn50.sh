# #!/bin/bash
#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python main_bca.py   --config configs_rn \
                                            --datasets I/A/V/R/S \
                                            --backbone RN50 \