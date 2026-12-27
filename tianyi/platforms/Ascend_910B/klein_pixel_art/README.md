# Pixel Art LoRA for FLUX.2 Klein 4B on Ascend 910B

The runner downloads [Klein 4B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-4B) and the [Pixel Art LoRA](https://huggingface.co/Limbicnation/pixel-art-lora). It uses the [A100 settings](../../../models/klein_pixel_art/config.json) for 512 × 512 images.

```sh
bash tianyi/platforms/Ascend_910B/klein_pixel_art/run.sh --prompt 'A bench under a cherry tree' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model klein_pixel_art
```
