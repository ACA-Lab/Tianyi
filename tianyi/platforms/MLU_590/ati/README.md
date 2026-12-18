# ATI on MLU590

[ATI](https://github.com/bytedance/ATI) animates a still image using a text prompt and moving points. It follows the fish trajectory from the author's example unless you pass another track with `--track`. The runner downloads [ATI](https://huggingface.co/bytedance-research/ATI) and the [Wan2.1 encoders and VAE](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) from Hugging Face.

## Inference

Place the input image in `outputs/` and run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/ati/run.sh \
  --image /outputs/input.png --prompt 'A fish swims through a reef' \
  --seed 42 --output /outputs/generated.mp4
```

The sampler uses the [A100 configuration](../../../models/ati/config.json) for 81 frames at 16 fps, 40 UniPC steps, shift 5 and guidance 5. One MLU590 handles the full sequence, including the padding used on four A100s. The host computes the double-precision rotations with AVX2.

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ati
```

The [VBench I2V runner](../../../../evaluation/vbench_i2v/README.md) downloads 15 image and prompt pairs and uses the same fish track for all of them. With seeds 42–56 the ten-dimension mean was 0.837043 on MLU590 and 0.843435 on A100.
