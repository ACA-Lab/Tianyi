# Boogu Image 0.1 Base on Ascend 910B

The first run downloads [Boogu Image 0.1 Base](https://huggingface.co/Boogu/Boogu-Image-0.1-Base/tree/334ad7e5c6343d33308b306127e047b133e86926). The [50-step preset](../../../models/boogu_image_01_base/config.json) generates a 2048 × 2048 image.

```bash
bash tianyi/platforms/Ascend_910B/boogu_image_01_base/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/boogu_image_01_base/bench.png
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B and A100 both scored **0.975**. The 910B run passed all 80 single-object prompts and 19 of 20 two-object prompts.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model boogu_image_01_base
```
