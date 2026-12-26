# Hitokomoru Diffusion

Hitokomoru Diffusion is a Stable Diffusion text-to-image model for anime
illustrations. C500 and A100 use the same FP16 weights and generate 512 × 512
images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator.
[Published weights](https://huggingface.co/Linaqruf/hitokomoru-diffusion/tree/5a70775f860952982d3353961c3e7b1ad84cc9c1)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the model on first use.

```sh
bash tianyi/platforms/MUXI_C500/hitokomoru_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hitokomoru_diffusion/bench.png
```

GenEval scores the same 100 prompts as A100. The archived GenEval scores were
**0.64375** on C500 and **0.625** on A100.
[GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hitokomoru_diffusion
```
