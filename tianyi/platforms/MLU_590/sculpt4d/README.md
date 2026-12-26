# Sculpt4D on MLU590

[Sculpt4D](https://github.com/TencentARC/Sculpt4D) reconstructs a moving object as a sequence of meshes. The runner downloads the [BF16 checkpoint](https://huggingface.co/TencentARC/Sculpt4D/tree/8783aa31ea7574de21e22065b8f1a9a576d6e6ec/blockmask_bf16), Hunyuan3D-2.1 and DINOv2-large from Hugging Face. MLU590 uses PyTorch attention over the visible blocks of the model's temporal mask.

## Inference

The default is 50 steps. For the benchmark settings, use 12 steps, guidance 5 and the same initial noise across the eight frames.

Example input · [rotating-cube](../../../models/sculpt4d/rotating-cube/)

```sh
bash tianyi/platforms/MLU_590/sculpt4d/run.sh \
  --input-dir /workspace/tianyi/models/sculpt4d/rotating-cube \
  --output-dir /outputs/meshes --seed 42 \
  --steps 12
```

## MV4DBench

The evaluation downloads [five assets](../../../../evaluation/mv4dbench_sculpt4d/fixtures.json) from [MV4DBench](https://huggingface.co/datasets/SnoopyFan/MV4DBench) and uses seeds 42–46. For each of the 40 meshes it samples 10,000 points per surface and measures nearest-neighbor distances in both directions. Mean Chamfer-L1 was **0.164141** on MLU590 and **0.164896** on A100. Lower is better.

```sh
python3 evaluation/mv4dbench_sculpt4d/evaluate_MLU590.py --model sculpt4d
```
