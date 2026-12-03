# Z-Image Fun Distill 4-Step 2603

The 2603 four-step adapter runs on the original Z-Image base at strength 0.8. The archived run used one A100 with BF16 model CPU offload, 512 × 512 pixels, four steps, guidance 1 and a CPU generator. [Published weights](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill/tree/f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c) · [Sampling settings](config.json)

```sh
bash tianyi/models/z_image_fun_distill_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_fun_distill_4step/bench.png
```

GenEval accepted 78/80 single-object and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.8875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_fun_distill_4step
```
