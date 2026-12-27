# LCM SSD-1B on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner loads [SSD-1B](https://modelscope.cn/models/AI-ModelScope/SSD-1B) and the [LCM UNet](https://huggingface.co/latent-consistency/lcm-ssd-1b).

```bash
bash tianyi/platforms/Ascend_910B/lcm_ssd_1b/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model lcm_ssd_1b
```
