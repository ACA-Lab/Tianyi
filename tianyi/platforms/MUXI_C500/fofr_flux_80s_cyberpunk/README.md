# FLUX 80s Cyberpunk on MetaX C500

FLUX 80s Cyberpunk is a FLUX.1-dev LoRA for images inspired by 1980s cyberpunk. C500 uses the same BF16 base and LoRA as A100, with CPU offload, 512 × 512 output, 20 FlowMatch Euler steps, guidance 3.5, and a seeded CUDA generator. [Published LoRA](https://huggingface.co/fofr/flux-80s-cyberpunk/tree/6dbd03d40f8bb045a77cbc4238e269b7c89490c2)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned LoRA from Hugging Face and the FLUX.1-dev base from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/platforms/MUXI_C500/fofr_flux_80s_cyberpunk/run.sh \
  --prompt 'an 80s cyberpunk detective walking through a neon-lit market' \
  --seed 42 --output /outputs/cyberpunk.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.81875** on C500 and **0.79375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_flux_80s_cyberpunk
```
