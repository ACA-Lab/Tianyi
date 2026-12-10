# Wan2.1 T2V 1.3B Diffusers on MLU590

Wan2.1 generates 81 frames at 832 × 480 and exports them at 15 fps. Qwen2.5-14B-Instruct expands each English prompt using the request seed before the 50-step UniPC sampler runs. Wan uses the same seed in a separate CPU generator. The model, prompt expander and FP32 VAE run on one 80 GiB MLU590. Qwen uses PyTorch attention on MLU590. The UniPC coefficient solve runs on CPU. The first run downloads both pinned checkpoints from Hugging Face. [Wan checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b) · [Sampling settings](../../../models/wan21_t2v_1_3b/config.json)

```sh
bash tianyi/platforms/MLU_590/wan21_t2v_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_1_3b/sample.mp4
```

The VBench command generates 15 clips and scores 16 dimensions on CPU. The archived mean was **0.731245** on MLU590 and **0.766279** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_1_3b
```
