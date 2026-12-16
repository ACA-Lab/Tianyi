# HunyuanVideo Cartoon LoRA on MetaX C500

The [Cartoon LoRA](https://huggingface.co/strangerzonehf/Hunyuan-t2v-Cartoon-LoRA)
adds a cartoon style to the [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo)
text-to-video model. The launcher downloads both checkpoints and the
[FastHunyuan text encoders](https://huggingface.co/FastVideo/FastHunyuan)
from Hugging Face. It fuses the rank-64 adapter at strength 1.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. The [A100 sampler](../../../models/hunyuan_cartoon_lora/config.json)
uses a BF16 transformer, FP16 text encoders and VAE, and CPU offload.
It runs 35 steps with guidance 1, embedded guidance 6 and flow shift 7.

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_cartoon_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench T2V proxy](../../../../evaluation/vbench_t2v/README.md) generates
one clip per prompt with seeds 42–56. Each of the 15 clips contains
33 frames at 512 × 320 and 24 fps. The CPU scorer averages 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hunyuan_cartoon_lora
```
