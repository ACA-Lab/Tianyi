# Z-Image-Turbo-Art on Ascend 910B

The [Art checkpoint](https://huggingface.co/wikeeyang/Z-Image-Turbo-Art) replaces the transformer in [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo). The default is 9 steps at 1024 × 1024.

```sh
bash tianyi/platforms/Ascend_910B/z_image_turbo_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo_art
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B and A100 both scored **0.90**.
