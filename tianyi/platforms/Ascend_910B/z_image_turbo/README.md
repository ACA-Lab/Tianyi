# Z-Image-Turbo on Ascend 910B

[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) generates a 1024 × 1024 image in 9 steps by default.

```sh
bash tianyi/platforms/Ascend_910B/z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_turbo
```

On the first 100 [GenEval prompts](../../../../evaluation/geneval/), 910B scored **0.95** and A100 scored **0.925**.
