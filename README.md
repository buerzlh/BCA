# Bayesian Test-Time Adaptation for Vision-Language Models

[![Paper](https://img.shields.io/badge/Paper-CVPR2025-blue)](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_Bayesian_Test-Time_Adaptation_for_Vision-Language_Models_CVPR_2025_paper.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-Version-b31b1b.svg)](https://arxiv.org/pdf/2503.09248) <!-- Replace with actual link when available -->
[![GitHub](https://img.shields.io/badge/Code-GitHub-green)](https://github.com/buerzlh/BCA)

This repository contains the official code for the CVPR 2025 paper:

> **Bayesian Test-Time Adaptation for Vision-Language Models**  
> Lihua Zhou, Mao Ye, Shuaifeng Li, Nianxin Li, Xiatian Zhu, Lei Deng, Hongbin Liu, Zhen Lei  
> [CVPR 2025 Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhou_Bayesian_Test-Time_Adaptation_for_Vision-Language_Models_CVPR_2025_paper.pdf)

An extended version of this work, titled **"Bayesian Test-time Adaptation for Object Recognition and Detection with Vision-language Models"**, has been uploaded to [arxiv](https://arxiv.org/abs/2510.02750) and the code will be publicly available at [GitHub](https://github.com/buerzlh/Bayesian-Class-Adaptation-plus ).


## 📌 Overview

Test-time adaptation (TTA) aims to adapt pre-trained vision-language models (e.g., CLIP) to new, potentially out-of-distribution test data without requiring labeled data or backpropagation. Existing TTA methods typically focus on adapting class embeddings — effectively updating the **likelihood** — while keeping the **prior** fixed, which limits their ability to handle significant distribution shifts.

In this work, we reframe TTA as a **Bayesian inference problem**, where prediction is based on the posterior:

$$
P(Y|x) = \sum_m P(\mu_m|x) \cdot P(Y|\mu_m)
$$

Here, $P(\mu_m|x)$ is the **likelihood** (similarity between image and class embedding), and $P(Y|\mu_m)$ is the **class prior** — often ignored in prior works.

We propose **Bayesian Class Adaptation (BCA)**, a novel and efficient framework that:
- ✅ Continuously updates **class embeddings** to adapt the **likelihood**
- ✅ Dynamically updates the **prior** using incoming sample posteriors
- ✅ Achieves strong performance with minimal computational overhead


## 🚀 Method Summary

At each test step:
1. **Embedding**: Encode input image $x_i$ into visual embedding $f_i^v$
2. **Likelihood Adaptation**: Compute similarity with class embeddings $\{\mu_m\}$, select top match $\mu_s$, and update it via exponential moving average if confidence > threshold $\tau$
3. **Prior Adaptation**: Compute posterior $P(Y|x_i)$, then update the prior $P(Y|\mu_s)$ of matched class using the posterior

This lightweight statistical update avoids backpropagation and runs efficiently online.

See our paper for full algorithm details (Algorithm 1).

## ⚙️ Requirements and Environment Setup

While environment setup and dataset preparation follows [TDA's repository](https://github.com/kdiAAA/TDA), note that our environment differs slightly:

- **Python**: `3.11.9`
- **PyTorch**: `2.1.2`


## ▶️ How to Run
All experimental scripts are provided in the `scripts/` folder. Simply run:

```bash
# Example: Run BCA on Cross-Domain benchmark (ResNet-50)
bash scripts/run_cd_benchmark_rn50.sh

# Example: Run BCA on Cross-Domain benchmark (ViT-B/16)
bash scripts/run_cd_benchmark_vit.sh
```


## 🙏 Acknowledgements

We thank the authors of the following open-source projects for making their code publicly available:
- [TDA: Efficient Test-Time Adaptation of VLMs](https://github.com/kdiAAA/TDA )
- [DPE-CLIP: Distribution Propagation for CLIP](https://github.com/zhangce01/DPE-CLIP )

This work would not have been possible without their contributions.

## 📄 Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@inproceedings{zhou2025bayesiancvpr,
  title={Bayesian test-time adaptation for vision-language models},
  author={Zhou, Lihua and Ye, Mao and Li, Shuaifeng and Li, Nianxin and Zhu, Xiatian and Deng, Lei and Liu, Hongbin and Lei, Zhen},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={29999--30009},
  year={2025}
}

@article{zhou2025bayesian,
  title={Bayesian Test-time Adaptation for Object Recognition and Detection with Vision-language Models},
  author={Zhou, Lihua and Ye, Mao and Li, Shuaifeng and Li, Nianxin and Wu, Jinlin and Zhu, Xiatian and Deng, Lei and Liu, Hongbin and Luo, Jiebo and Lei, Zhen},
  journal={arXiv preprint arXiv:2510.02750},
  year={2025}
}

```
