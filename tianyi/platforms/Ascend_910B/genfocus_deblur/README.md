# Genfocus deblurNet on Ascend 910B

Save a blurred photo as `outputs/input.jpg`. The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [deblurNet adapter](https://huggingface.co/nycu-cplab/Genfocus-Model).

```bash
bash tianyi/platforms/Ascend_910B/genfocus_deblur/run.sh --image /outputs/input.jpg --prompt 'a sharp photo with everything in focus' --output /outputs/sharp.png
```

Evaluate the 50 [Wikimedia Commons photos](../../../../evaluation/commons_deblur/).

```bash
python3 -m evaluation.commons_deblur.evaluate_ascend910b --model genfocus_deblur
```
