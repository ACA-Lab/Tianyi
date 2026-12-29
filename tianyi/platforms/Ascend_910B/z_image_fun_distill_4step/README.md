# Z-Image Fun Distill 4-Step 2603 on Ascend 910B

The [four-step adapter](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill/tree/f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c) runs at scale 0.8 on [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image). The default output is 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/z_image_fun_distill_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.85625**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model z_image_fun_distill_4step
```
