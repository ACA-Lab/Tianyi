# ZenCtrl on Ascend 910B

Generate a product photo with the [subject LoRA](https://huggingface.co/fotographerai/zenctrl_tools) and [FLUX.1-schnell](https://modelscope.cn/models/black-forest-labs/FLUX.1-schnell).

```bash
bash tianyi/platforms/Ascend_910B/zenctrl/run.sh --image /workspace/tianyi/models/zenctrl/mug.png \
    --prompt "A studio photograph of this object on a white background" --seed 42 --output /outputs/mug.png
```

The [GSO-30 benchmark](../../../../evaluation/zenctrl_gso30/) uses [DINOv2-large](https://huggingface.co/facebook/dinov2-large) to match 30 generated images against 450 gallery views.

```bash
bash tianyi/platforms/Ascend_910B/zenctrl/run.sh --evaluate --work-dir /outputs/zenctrl/gso30
```
