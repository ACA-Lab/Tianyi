# Remade Fire on MLU590

[Remade Fire](https://huggingface.co/Remade-AI/Fire) is a LoRA for generating fire effects with [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). The launcher downloads both checkpoints from Hugging Face, merges the 400 LoRA pairs on CPU and splits the transformer across two MLU590 cards.

## Inference

Run from the repository root with the shared MLU590 image. The sampler reads the A100 sine and cosine tables from `$HF_HOME/tianyi/a100-sincos`. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy the directory to the MLU host.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_fire/run.sh \
  --prompt 'Flames rising from a campfire at dusk' \
  --seed 42 --output /outputs/remade_fire/sample.mp4
```

The [shared settings](../../../models/remade_fire/config.json) produce 9 frames at 480 × 320 and 8 fps. UniPC runs 12 steps with guidance 6 and shift 5.

## Evaluation

```bash
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_fire
```

The evaluator generates one clip per [VBench prompt](../../../../evaluation/vbench_t2v/fixtures.json) with seeds 42–56. The CPU scorer checks each clip on its assigned dimension and five more dimensions shared by all clips. The short-video proxy averages the 16 dimension scores and writes `outputs/remade_fire/vbench-t2v15-mlu590/vbench_metrics.json`.
