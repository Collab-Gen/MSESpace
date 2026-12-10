<div align="center">
<h2>MSESpace: Benchmarking Multi-Shot Video Editing</h2>

**Jiayang Xu**<sup>1,&#42;</sup> · **Majun Zhang**<sup>1,&#42;</sup> · **Xiaoda Yang**<sup>1</sup> · **Jinting Wang**<sup>2</sup> · **Sashuai Zhou**<sup>1</sup><br>
**Zehan Wang**<sup>1,‡</sup> · **Siyu Chen**<sup>1</sup> · **Changhao Pan**<sup>1</sup> · **Chenyuhao Wen**<sup>1</sup> · **Fan Zhuo**<sup>1</sup> · **Zhou Zhao**<sup>1,†</sup>

<sup>1</sup> Zhejiang University, Hangzhou, China<br>
<sup>2</sup> The Hong Kong University of Science and Technology (Guangzhou), Guangzhou, China

<sup>&#42;</sup> Equal Contribution &emsp; <sup>‡</sup> Project Leader &emsp; <sup>†</sup> Corresponding Author

Contact: [jiayangxu@zju.edu.cn](mailto:jiayangxu@zju.edu.cn), [zhaozhou@zju.edu.cn](mailto:zhaozhou@zju.edu.cn)

<a href="https://aaai.org/conference/aaai/aaai-27/" title="Accepted to AAAI 2027"><img src="https://img.shields.io/badge/AAAI-2027-blue" alt="AAAI 2027"></a>
<a href="https://arxiv.org/abs/2612.10998" title="MSESpace paper on arXiv"><img src="https://img.shields.io/badge/arXiv-MSESpace-red" alt="arXiv paper"></a>
<a href="https://huggingface.co/datasets/USERNAME/MSESpace" title="Hugging Face dataset link placeholder"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow" alt="Hugging Face Dataset (placeholder)"></a>
<a href="#evaluate-edited-videos"><img src="https://img.shields.io/badge/Evaluation-Qwen3.5--9B-blue" alt="Evaluation: Qwen3.5-9B"></a>

</div>

**MSESpace** is a benchmark for multi-shot video editing. This repository provides
**560 editing prompts for 30 generated source videos** and an evaluation pipeline
using **Qwen3.5-9B** for local visual-language scoring.

![MSESpace benchmark overview](assets/teaser.png)

## News

- **[2026.12.8]** 🚀 The MSESpace code is now available!
- **[2026.12.1]** 🎉 MSESpace has been accepted to **AAAI 2027**!

## Dataset

Prompts are in `data/prompts/T1.json`–`T9.json`. Place the source videos in
`data/videos/`.

| Task | Editing operation | Prompts |
| --- | --- | ---: |
| T1 | Cross-shot replacement | 60 |
| T2 | Cross-shot attribute editing | 60 |
| T3 | Cross-shot addition and removal | 80 |
| T4 | Global style transfer | 60 |
| T5 | Global lighting editing | 60 |
| T6 | Global background replacement | 60 |
| T7 | Shot reordering | 60 |
| T8 | Cinematic reshooting | 60 |
| T9 | Cross-shot composite editing | 60 |
| Total | | 560 |

## Installation

```bash
conda create -n msespace python=3.11 -y
conda activate msespace
conda install -c conda-forge ffmpeg -y
python -m pip install 'pip>=24' 'setuptools>=68,<81' wheel
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c requirements-linux-py311.lock -r requirements.txt
```

## Model checkpoints

```bash
python scripts/download_checkpoints.py
python -m msespace.eval.preflight
```

## Evaluate edited videos

![MSESpace evaluation pipeline](assets/evaluation_pipeline.png)

Place edited videos in `edited/T1/`, …, `edited/T9/`, named `<sample_id>.mp4`.
For multiple outputs per prompt, use `<sample_id>_k0.mp4`, `<sample_id>_k1.mp4`, …
and set `--num-samples`.

```bash
python -m msespace.eval.run \
  --edited-dir /path/to/edited \
  --output-dir outputs/my_editor \
  --name my_editor --gpus 0
```

Use `--gpus 0,1` for multiple GPUs, `--tasks T1 T9` to select tasks, and `--resume`
to continue a run. Use `--data-root` to specify another dataset directory.

## Results

Results are saved in `outputs/my_editor/`, including `summary.csv`, `summary.json`,
and `summary.md`.

| Metric | Meaning |
| --- | --- |
| PSQ | Per-shot visual quality |
| SCMR | Shot-count matching rate |
| EE | Edit instruction fulfillment |
| NEP | Preservation outside the edited region |
| CSEP | Cross-shot edit persistence |
| USP | Preservation of unedited shots |
| TAC | Temporal anchor consistency |
