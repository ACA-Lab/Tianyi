# SDXL DexiNed ControlNet on Ascend 910B

Generate from a soft-edge map using [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) and [SargeZT’s ControlNet](https://huggingface.co/SargeZT/controlnet-sd-xl-1.0-softedge-dexined).

```bash
bash tianyi/platforms/Ascend_910B/sdxl_dexined_controlnet/run.sh --image /workspace/tianyi/models/sdxl_dexined_controlnet/soft-edges.png \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/dexined.png
```

Score edge F1 on [25 COCO images](../../../../evaluation/coco_control/). [DexiNed](https://huggingface.co/kornia/dexined) runs on CPU. The regenerated maps differed from the A100 maps by at most one gray level. On the same 25 outputs, F1 changed from 0.878875 to 0.878867.

```bash
python3 -m evaluation.coco_control.evaluate_ascend910b --model sdxl_dexined_controlnet
```
