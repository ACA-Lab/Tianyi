# Fluently XL Final on MLU590

[Fluently XL Final](https://huggingface.co/fluently/Fluently-XL-Final/tree/702ff88eefe04510f69707bb7bb960408b2674be)
is an SDXL text-to-image model. The [shared configuration](../../../models/fluently_xl_final/config.json)
uses the author's negative prompt, 25 Euler ancestral steps and guidance 5.

## Inference

Accept the license on Hugging Face and set `HF_TOKEN` before the first
download. Run from the repository root with the
[shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```sh
bash tianyi/platforms/MLU_590/fluently_xl_final/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images at
768 × 768 with seeds 42–141. The MLU launcher follows the A100 Philox
sequence for the initial noise and each sampling step. FP16 rounding can
differ between platforms.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fluently_xl_final
```
