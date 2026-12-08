# SDXL Little Tinies on MetaX C500

Little Tinies is an SDXL LoRA for small illustrated subjects. Both runners load the adapter at scale 1 and generate 768 × 768 images in FP16 with 20 Euler steps, guidance 5 and a seeded CUDA generator. [Adapter](https://huggingface.co/alvdansen/littletinies/tree/b2de82a8d0310c383342d939ab4f811c6f65adc0) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_little_tinies/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_little_tinies/bench.png
```

The 100-prompt GenEval run scored **0.79375** on C500 and **0.80625** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_little_tinies
```
