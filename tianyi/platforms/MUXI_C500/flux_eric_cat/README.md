# FLUX Eric Cat LoRA on MetaX C500

Eric Cat is a FLUX.1-dev adapter trained to generate images of its cat subject. It uses the same FP16 denoiser, FP32 VAE decoding and sampling parameters as A100. C500 offloads model components to host memory between uses. It generates 1024 × 1024 images in 28 Flow Match Euler steps with guidance 3.5 and a 512-token limit. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Eric Cat adapter](https://huggingface.co/ginipick/flux-lora-eric-cat/tree/c82cfae7839396f698cbb6c9937af3c447b90f62)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/flux_eric_cat/run.sh \
  --prompt 'A cat sits on a sunny windowsill' --seed 42 --output /outputs/flux_eric_cat/cat.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.9125 on C500 and 0.90625 on A100 across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_eric_cat
```
