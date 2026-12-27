# TemporalNet XL on Ascend 910B

Save a clip as `outputs/input.mp4`. The runner downloads [TemporalNet XL](https://huggingface.co/CiaraRowles/controlnet-temporalnet-sdxl-1.0), [Canny](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0) and [SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

```bash
bash tianyi/platforms/Ascend_910B/temporalnet_xl/run.sh --video /outputs/input.mp4 --prompt "Paint the scene in watercolor" --output /outputs/edit.mp4
```

Score eight frames from each of 15 [LOVEU-TGVE](../../../../evaluation/loveu_tgve/) clips with [CLIP](https://huggingface.co/openai/clip-vit-large-patch14).

```bash
python3 -m evaluation.loveu_tgve.evaluate_ascend910b
```
