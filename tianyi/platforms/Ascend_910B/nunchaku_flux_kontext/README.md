# Nunchaku FLUX.1 Kontext on Ascend 910B

Save your image as `outputs/input.jpg`. The runner downloads the [INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-flux.1-kontext-dev) and the [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev) and runs 28 steps.

```bash
bash tianyi/platforms/Ascend_910B/nunchaku_flux_kontext/run.sh --image /outputs/input.jpg --prompt 'Change the sky to a sunset.' --seed 42 --output /outputs/edit.png
```

Score the 50 [ImgEdit instructions](https://huggingface.co/datasets/sysuyy/ImgEdit).

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model nunchaku_flux_kontext
```
