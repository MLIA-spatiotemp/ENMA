<div align="center">

<h1>Autoregressive transformer for generative neural PDE operators.</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2506.06158">
    <img src="https://img.shields.io/badge/ArXiv-2506.06158-%23840707.svg" alt="ArXiv">
  </a>
  <a href="https://enma-pde.github.io/">
    <img src="https://img.shields.io/badge/Webpage-ENMA-%237CB4F7.svg" alt="ENMA Webpage">
  </a>
</p>

<a href="https://itsakk.github.io/">Armand Kassaï Koupaï</a><sup>1,&ast;</sup>,
<a href="https://2ailesb.github.io/">Lise Le Boudec</a><sup>1,&ast;</sup>,
<a href="https://scholar.google.com/citations?hl=en&user=fKlo-lUAAAAJ">Louis Serrano</a><sup>1</sup>,
<a href="https://pages.isir.upmc.fr/gallinari/">Patrick Gallinari</a><sup>1,2</sup><br>

<sup>1</sup> Sorbonne Université, CNRS, ISIR, F-75005 Paris, France<br>
<sup>2</sup> Criteo AI Lab, Paris, France<br>
<sup>&ast;</sup> Equal contribution.

</div>
We present **ENMA** , a neural operator model for time-dependent parametric PDEs using an autoregressive generation, without any quantization. ENMA is able to perform dynamics forecasting in a compressed-space and can generalize to unseen PDE parameters in an in-context manner.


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
