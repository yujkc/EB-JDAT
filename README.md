<div align="center">

# Your Classifier Can Do More: Towards Balancing the Gaps in Classification, Robustness, and Generation



🎉 **Accepted by CVPR 2026** 🎉

[![Paper](https://img.shields.io/badge/Paper-arxiv%202026-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2505.19459)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<p align="center">
  <em>A unified energy-based framework that simultaneously achieves<br><strong>high classification accuracy</strong>, <strong>adversarial robustness</strong>, and <strong>high-quality generation</strong>.</em>
</p>

---

</div>

## 📋 Overview

Joint Energy-based Models (JEMs) are well known for their ability to unify classification and generation within a single framework. Despite their promising generative and discriminative performance, their robustness remains far inferior to adversarial training (AT), which, conversely, achieves strong robustness but sacrifices clean accuracy and lacks generative ability. This inherent trilemma—balancing classification accuracy, robustness, and generative capability—raises a fundamental question: Can a single model achieve all three simultaneously? To answer this, we conduct a systematic energy landscape analysis of clean, adversarial, and generated samples across various JEM and AT variants. We observe that AT reduces the energy gap between clean and adversarial samples, while JEMs narrow the gap between clean and synthetic ones. This observation suggests a key insight: if the energy distributions of all three data types can be aligned, we might bridge their performance disparities. Building on this idea,  we propose Energy-based Joint Distribution Adversarial Training (EB-JDAT), a unified generative-discriminative-robust framework that maximizes the joint probability of clean and adversarial distribution. EB-JDAT introduces a novel min–max energy optimization to explicitly aligning energies across clean, adversarial, and generated samples. Extensive experiments on CIFAR-10, CIFAR-100, and ImageNet subsets demonstrate that EB-JDAT achieves state-of-the-art robustness while maintaining near-original accuracy and competitive generation quality of JEMs, effectively achieving a new trade-off frontier between accuracy, robustness, and generation.



## 🚀 Getting Started

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.4

### Installation

```bash
git clone https://github.com/yujkc/EB-JDAT.git
cd EB-JDAT
pip install -r requirements.txt
```

### Project Structure

```
EB-JDAT/
├── EB-JDAT-JEM++/                # EB-JDAT on JEM++
│   ├── models/                   # WideResNet, YOPO backbone
│   ├── torchattacks/             # Adversarial attack library
│   ├── Task/                     # Data loading, FID, evaluation utils
│   ├── train_jempp.py            # Training script
│   ├── eval_jempp.py             # Evaluation script
│   └── train.sh                  # Quick-start training command
│
├── EB-JDAT-SADAJEM/              # EB-JDAT on SADAJEM
│   ├── models/                   # WideResNet backbone
│   ├── torchattacks/             # Adversarial attack library
│   ├── Task/                     # Data loading, FID, evaluation utils
│   ├── train_sadajem.py          # Training script
│   ├── eval_sadajem.py           # Evaluation script
│   ├── sam.py                    # SAM optimizer
│   └── train.sh                  # Quick-start training command
│
└── requirements.txt
```

## 🏋️ Training

### EB-JDAT-JEM++ (on CIFAR-10)

```bash
cd EB-JDAT-JEM++

CUDA_VISIBLE_DEVICES=0 python train_jempp.py \
  --dataset cifar10 \
  --lr 0.01 --optimizer sgd \
  --p_x_weight 1 --p_y_given_x_weight 1 \
  --p_x_xadv_weight 1 --p_y_given_xadv_weight 1 \
  --sigma 0.03 --width 10 --depth 28 \
  --model yopo --norm batch \
  --n_epochs 150 --decay_epochs 40 80 120 \
  --n_steps 10 --in_steps 5 \
  --adv_steps 10 \
  --pyld_lr 0.2 \
  --plot_uncond --warmup_iters 1000 \
  --print_every 100
```

### EB-JDAT-SADAJEM (on CIFAR-10)

```bash
cd EB-JDAT-SADAJEM

CUDA_VISIBLE_DEVICES=0 python train_sadajem.py \
  --dataset cifar10 \
  --lr 0.01 --optimizer sgd \
  --px 1 --pyx 1 \
  --p_x_xadv_weight 0.1 --p_y_given_xadv_weight 1 \
  --sigma 0.03 --width 10 --depth 28 \
  --model wrn --norm batch \
  --n_epochs 200 --decay_epochs 50 100 150 \
  --n_steps 10 --adv_steps 10 \
  --sgld_lr 1.0 --sgld_std 0.0 \
  --plot_uncond --warmup_iters 1000 \
  --print_every 100
```

### Key Hyperparameters

| Parameter | Description | Default |
|:---|:---|:---:|
| `--n_steps` | Number of SGLD steps for sampling | 10 |
| `--adv_steps` | Number of PGD steps for adversarial generation | 10 |
| `--p_x_weight` / `--px` | Weight for $\mathcal{L}_{p(x)}$ | 1.0 |
| `--p_y_given_x_weight` / `--pyx` | Weight for $\mathcal{L}_{p(y\|x)}$ | 1.0 |
| `--p_x_xadv_weight` | Weight for $\mathcal{L}_{p(x_{\text{adv}}\|x)}$ | 1.0 |
| `--p_y_given_xadv_weight` | Weight for $\mathcal{L}_{p(y\|x_{\text{adv}})}$ | 1.0 |

## 📊 Evaluation

We support evaluation across three axes: **classification**, **robustness**, and **generation**.

### Classification Accuracy

```bash
python eval_jempp.py --load_path /path/to/checkpoint.pt --eval test_clf --dataset cifar_test
```

### Adversarial Robustness

**PGD Attack** (L∞, ε = 8/255):

```bash
python eval_jempp.py --load_path /path/to/checkpoint.pt --eval PGD --dataset cifar_test
```

**AutoAttack** (L∞, ε = 8/255):

```bash
python eval_jempp.py --load_path /path/to/checkpoint.pt --eval AA --dataset cifar_test
```

### Generation Quality (FID)

```bash
python eval_jempp.py --load_path /path/to/checkpoint.pt --eval fid --dataset cifar10
```

### Conditional Samples

```bash
python eval_jempp.py --load_path /path/to/checkpoint.pt --eval cond_samples --dataset cifar10
```

> **Note**: Replace `eval_jempp.py` with `eval_sadajem.py` for the SADAJEM variant. All evaluation commands follow the same interface.




## 📖 Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@misc{jiang2026classifiermorebalancinggaps,
      title={Your Classifier Can Do More: Towards Balancing the Gaps in Classification, Robustness, and Generation}, 
      author={Kaichao Jiang and He Wang and Xiaoshuai Hao and Xiulong Yang and Ajian Liu and Qi Chu and Yunfeng Diao and Richang Hong},
      year={2026},
      eprint={2505.19459},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2505.19459}, 
}
```

## 📄 License

This project is released under the [MIT License](LICENSE).

---

<div align="center">
<sub>If you have any questions, feel free to open an issue or contact us. ⭐ Star this repo if you find it useful!</sub>
</div>
