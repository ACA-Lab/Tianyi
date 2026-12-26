# Cosmos 7B Video2World FP8 on MLU590

Cosmos animates a still image from a text prompt. The [ComfyUI workflow](../../../models/cosmos_7b_video2world_fp8/workflow.json) uses the [FP8 transformer and OldT5 weights](https://huggingface.co/calcuis/cosmos/tree/810eab47a39a26b0c2fdd4c737024f4682b8e9ec) and a BF16 VAE. It runs 20 res_multistep steps with Karras scheduling and CFG 6.5.

## Inference

The first run downloads the three checkpoints. The output contains 49 frames at 704 × 704 and 24 fps.

Example input · [bear.jpg](../../../models/cosmos_7b_video2world_fp8/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/cosmos_7b_video2world_fp8/run.sh \
  --image /workspace/tianyi/models/cosmos_7b_video2world_fp8/bear.jpg \
  --prompt 'A bear in the water' \
  --seed 42 --output /outputs/cosmos_7b_video2world_fp8/bear.mp4
```

## Evaluation

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) generates 15 clips with seeds 42–56. The mean across 10 dimensions was 0.731705 on MLU590 and 0.728386 on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cosmos_7b_video2world_fp8
```
