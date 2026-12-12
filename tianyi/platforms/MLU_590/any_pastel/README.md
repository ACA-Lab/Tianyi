# AnyPastel on MLU590

[AnyPastel](https://huggingface.co/m4gnett/any-pastel/tree/2b99740da406d414a0e778d6f1c2b88b71b684f6)
combines Anything v4.5 and Pastel Mix for anime illustrations. Both platforms
use the `AnyPastel-nsfw-fp16.safetensors` variant with its own CLIP and VAE.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the checkpoint from Hugging Face and the SD 1.5
configuration from ModelScope. The [A100 settings](../../../models/any_pastel/config.json)
generate a 512 × 512 image in FP16 with 50 DDIM steps and guidance 7.5.

```bash
tianyi/platforms/MLU_590/any_pastel/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100 prompts
with CPU seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. The two categories have equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model any_pastel
```
