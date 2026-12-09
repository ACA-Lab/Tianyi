# Stable Diffusion v1.4 on MetaX C500

Stable Diffusion v1.4 generates images from a text prompt. The C500
launcher shares the A100 inference code and loads the original CompVis
checkpoint. Both use FP16, 512 × 512 output, 50 PLMS steps, guidance
7.5 and seeded GPU noise.
[Checkpoint](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original/tree/f0bb45b49990512c454cf2c5670b0952ef2f9c71) · [CompVis sampling example](https://github.com/CompVis/stable-diffusion#reference-sampling-script)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd_v1_4_original/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_v1_4_original/bench.png
```

GenEval uses the same 100 prompts, seeds 42–141 and scorer on both
platforms. C500 scored **0.6750** and A100 scored **0.6500**.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_v1_4_original
```
