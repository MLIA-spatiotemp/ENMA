<div align="center">

<h1>Autoregressive transformer for generative neural PDE operators.</h1>

<p align="center">

<p align="center">
  <a href="https://arxiv.org/pdf/2506.06158">
    <img src="https://img.shields.io/badge/ArXiv-2512.14169-%23840707.svg" alt="ArXiv">
  </a>
  <a href="https://enma-pde.github.io/">
    <img src="https://img.shields.io/badge/Webpage-ENMA-%237CB4F7.svg" alt="ENMA Webpage">
  </a>
</p>

Paper: [*ENMA: Tokenwise Autoregression for Generative Neural PDE Operators*](https://arxiv.org/pdf/2506.06158) — NeurIPS 2025. 
✨ Accepted as SPOTLIGHT ✨

## 1. Environment

```bash
git clone https://github.com/armandkassai/ENMA.git
cd ENMA

conda create -n enma python=3.10 -y
conda activate enma
pip install -e .
```

Add the runtime exports once (e.g. in `~/.bashrc`):

```bash
export WANDB_API_TOKEN=your_key
export WANDB_DIR=your_dir
export WANDB_CACHE_DIR=your_cache_dir
export MINICONDA_PATH=your_anaconda_path
```

## 2. Training

### 2.1 Train the VAE encoder

```bash
NUM_GPUS=2 ./scripts/vae.sh data=gs model=regular-2d model.token_dim=32
```

### 2.2 Train ENMA

```bash
NUM_GPUS=2 ./scripts/main.sh data=gs model=enma model.vae_embed_dim=32 \
  wandb.load_run_name=encoder-checkpoint.pt
```

Both launchers accept any Hydra override.

## 3. Citation

```bibtex
@inproceedings{kassai2025enma,
  title={ENMA: Tokenwise Autoregression for Generative Neural PDE Operators},
  author={Kassai, Armand and Le Boudec, Lise and Serrano, Louis and Gallinari, Patrick},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025}
}
```
