# Bonsai Image Binary 4B on MetaX C500

PrismML's Bonsai Image Binary generates images from text with a 1-bit
transformer and a 4-bit Qwen3 text encoder. The C500 launcher uses the
[A100 configuration](../../../models/bonsai_image_binary_4b_gemlite/config.json)
and [PrismML sampler](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu).
The packed layers use FP16 inputs and outputs with FP32 accumulation.
The VAE decodes in BF16.

PrismML publishes an [MLX edition](https://huggingface.co/prism-ml/bonsai-image-binary-4B-mlx-1bit/tree/d1b3ac11a7f1ba61d84b277339daeeed4a98e0e2)
of this model. Both GPU runs use the same GemLite checkpoint below.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run this command
from the repository root. The first run downloads the
[GemLite checkpoint](https://huggingface.co/prism-ml/bonsai-image-binary-4B-gemlite-1bit/tree/121529b06562ff8c5b75aa34c54c371d2655929b)
from Hugging Face. The sampler generates a 1024 × 1024 image in four FlowMatch
Euler steps with guidance 1 and shift 3.

```sh
bash tianyi/platforms/MUXI_C500/bonsai_image_binary_4b_gemlite/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141. The CPU detector scored the same 80 single-object
and 14 two-object images as correct on A100 and C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_binary_4b_gemlite
```
