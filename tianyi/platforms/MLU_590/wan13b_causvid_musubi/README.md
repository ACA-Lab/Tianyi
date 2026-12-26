# Wan 1.3B CausVid Musubi on MLU590

The [Musubi adapter](https://huggingface.co/AlekseyCalvin/Wan1.3B_CausVid_LoRA_MisubiDiffusers_Conversion) distills [Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) to four UniPC steps. The [A100 configuration](../../../models/wan13b_causvid_musubi/config.json) fixes both revisions, guidance 1 and the 17-frame, 256 × 256 output at 15 fps.

## Setup

Run this once on an A100 with PyTorch. Share `$HF_HOME/tianyi/a100-wan` with the MLU host, or copy that directory to the same location under its Hugging Face cache. The default cache is `~/.cache/huggingface`.

```sh
python3 tianyi/platforms/MLU_590/wan13b_causvid_musubi/tables.py
```

## Inference

Use the shared MLU590 image on an AVX2 host. The CPU handles UMT5 projections, attention, normalization and the transformer's linear layers to preserve BF16 rounding. The MLU runs rotary embeddings, modulation, residual updates, scheduler arithmetic and VAE decoding.

```sh
bash tianyi/platforms/MLU_590/wan13b_causvid_musubi/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan13b_causvid_musubi/sample.mp4
```

## Evaluation

[Environment and VBench assets](../../../../evaluation/vbench_t2v/README.md). The 15 prompts use seeds 42–56. The mean over 16 dimensions was **0.440618** on MLU590 and **0.441623** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan13b_causvid_musubi
```
