# Wan2.1 Cyberpunk Realistic on MLU590

The [Cyberpunk Realistic LoRA](https://huggingface.co/fofr/wan-14b-cyberpunk-realistic) animates a reference image with Wan2.1 I2V 14B 480P. The [shared workflow](../../../models/wan21_cyberpunk_realistic/workflow.json) applies the adapter at strength 1 to the Q4_K_M model and uses 12 UniPC steps, CFG 5 and shift 5.

## Inference

Run from the repository root to download the [pinned weights](../../../models/wan21_cyberpunk_realistic/config.json) and generate 17 frames at 832 × 480 and 8 fps.

Example input · [bear.jpg](../../../models/wan21_cyberpunk_realistic/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_cyberpunk_realistic/run.sh \
  --image /workspace/tianyi/models/wan21_cyberpunk_realistic/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_cyberpunk_realistic/sample.mkv
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_cyberpunk_realistic
```

[VBench-I2V](../../../../evaluation/vbench_i2v/) uses 15 image–prompt pairs and seeds 42–56. Each prompt is passed unchanged. The runner preserves the decoded WebP frames in FFV1 and scores one clip per prompt on CPU. The ten-dimension mean is a 17-frame proxy for the five-clip benchmark.
