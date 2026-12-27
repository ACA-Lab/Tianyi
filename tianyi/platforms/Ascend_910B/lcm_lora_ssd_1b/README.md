# LCM-LoRA for SSD-1B on Ascend 910B

Apply the [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-ssd-1b) to [SSD-1B](https://modelscope.cn/models/AI-ModelScope/SSD-1B). The editor resizes the input to 1024 × 1024 with Lanczos.

Save the source image as `outputs/input.jpg`. To evaluate, use the [ImgEdit subset](../../../../evaluation/imgedit/).

```bash
bash tianyi/platforms/Ascend_910B/lcm_lora_ssd_1b/run.sh --image /outputs/input.jpg --prompt 'A watercolor of a fishing village at sunset.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model lcm_lora_ssd_1b
```
