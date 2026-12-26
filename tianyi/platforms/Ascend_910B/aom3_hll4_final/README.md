# AOM3 HLL4 Final on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/hollowstrawberry/holotard), [CLIP-L](https://huggingface.co/unsloth/FLUX.1-schnell) and [A100 sampling settings](../../../models/aom3_hll4_final/config.json).

```bash
bash tianyi/platforms/Ascend_910B/aom3_hll4_final/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/aom3_hll4_final/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model aom3_hll4_final
```
