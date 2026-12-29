# Nunchaku Z-Image-Turbo on Ascend 910B

The first run downloads [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and the [INT4 R128 transformer](https://huggingface.co/nunchaku-ai/nunchaku-z-image-turbo). The [A100 settings](../../../models/nunchaku_z_image_turbo/config.json) use eight steps at 768 × 768.

```bash
bash tianyi/platforms/Ascend_910B/nunchaku_z_image_turbo/run.sh \
    --prompt 'a ceramic mug beside a plate of cherries' --seed 42 --output /outputs/mug.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nunchaku_z_image_turbo
```
