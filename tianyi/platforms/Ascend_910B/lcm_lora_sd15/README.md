# LCM-LoRA for Stable Diffusion 1.5 on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads [LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) from Hugging Face and [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) from ModelScope.

```bash
bash tianyi/platforms/Ascend_910B/lcm_lora_sd15/run.sh --image /outputs/input.jpg --prompt 'Turn the photo into a watercolor.' --output /outputs/edit.png
```

Score 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) requests with ImgEdit Judge.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model lcm_lora_sd15
```
