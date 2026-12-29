# Z-Image on Ascend 910B

The runner downloads [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) and generates a 720 × 1280 image in 50 steps with guidance scale 4.

```sh
tianyi/platforms/Ascend_910B/z_image/run.sh --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image
```

Mean category accuracy on the first 100 [GenEval prompts](../../../../evaluation/geneval/) was **0.975** on both 910B and A100.
