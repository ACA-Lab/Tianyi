# HunyuanImage 2.1 FP8 on MetaX C500

[HunyuanImage 2.1](https://huggingface.co/tencent/HunyuanImage-2.1) generates a 2048 × 2048 image and refines it in a second pass. Both stages use FP8 weights. The [A100 configuration](../../../models/hunyuanimage21/config.json) uses 50 base steps with guidance 3.5 and shift 5, then four refinement steps with shift 4. Prompt rewriting is disabled.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The image includes [Tencent’s pipeline](https://github.com/Tencent-Hunyuan/HunyuanImage-2.1/tree/307df8801d176740dafb67b2872c831cb9362cf9). The first run downloads the checkpoints from Hugging Face and [Glyph-SDXL-v2](https://modelscope.cn/models/AI-ModelScope/Glyph-SDXL-v2) from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/hunyuanimage21/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt with CPU seeds 42–141. The score gives equal weight to the single-object and two-object groups.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hunyuanimage21
```
