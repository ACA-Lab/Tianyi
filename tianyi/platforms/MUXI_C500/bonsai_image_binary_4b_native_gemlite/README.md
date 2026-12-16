# Bonsai Image Binary 4B with native GemLite on MetaX C500

PrismML's text-to-image model uses a 1-bit transformer and a 4-bit HQQ text
encoder. GemLite runs the packed layers in FP16 with MetaX Triton. The VAE
decodes in BF16.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. The first run downloads the [GemLite checkpoint](https://huggingface.co/prism-ml/bonsai-image-binary-4B-gemlite-1bit/tree/121529b06562ff8c5b75aa34c54c371d2655929b)
from Hugging Face. The [A100 configuration](../../../models/bonsai_image_binary_4b_gemlite/config.json)
and [PrismML sampler](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu)
generate a 1024 × 1024 PNG in four FlowMatch Euler steps with guidance 1.0.

```sh
bash tianyi/platforms/MUXI_C500/bonsai_image_binary_4b_native_gemlite/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per
prompt with CPU seeds 42–141. The CPU detector gave the same verdict on all
100 image pairs, with an overall score of **0.85** on each platform.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_binary_4b_native_gemlite
```
