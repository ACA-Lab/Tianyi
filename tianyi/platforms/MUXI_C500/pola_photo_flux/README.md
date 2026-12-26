# Pola Photo FLUX

Pola Photo FLUX is a LoRA for photographic image generation. C500 and A100 apply it at scale 1.0 to FLUX.1-dev in BF16 with model CPU offload. Both generate 512 × 512 images in 20 FlowMatch Euler steps with guidance 3.5 and a seeded device generator. [Published adapter](https://huggingface.co/alvdansen/pola-photo-flux/tree/9360b1a58aa450d9609c06cda7e7e1510a77b506) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Build the shared C500 image and select the assigned render node. The launcher downloads the base model and adapter. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/pola_photo_flux/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the first 100 prompts with seeds 42 through 141. The accepted C500 run scored **0.8875** with 78/80 single-object and 16/20 two-object prompts correct. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pola_photo_flux
```
