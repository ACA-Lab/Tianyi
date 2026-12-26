# Kohaku XL Delta on MLU590

Kohaku XL Delta is an SDXL fine-tune for anime illustrations. The pipeline loads
in FP16 and follows the checkpoint’s VAE precision settings for decoding.
On MLU590 both CLIP encoders process the 77 attention keys in blocks of 64 and
13. The UNet adds the bias after rounding each convolution result to FP16.

## Inference

Run from the repository root. The first run downloads the
[Diffusers components](https://huggingface.co/KBlueLeaf/Kohaku-XL-Delta/tree/ba7c1aeabc3cc6b3b01fd9688d6554d5940c0854)
from Hugging Face. The [A100 configuration](../../../models/kohaku_xl_delta/config.json)
uses 50 Euler steps at 512 × 512, guidance 7.5, an empty negative prompt and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/kohaku_xl_delta/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/kohaku_xl_delta/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 English prompts with seeds 42–594. The score is the mean accuracy across six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kohaku_xl_delta --full
```
