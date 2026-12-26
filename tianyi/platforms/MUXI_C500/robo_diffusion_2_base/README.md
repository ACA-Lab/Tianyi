# Robo Diffusion 2 Base on MetaX C500

[Robo Diffusion 2 Base](https://huggingface.co/nousr/robo-diffusion-2-base)
is a Stable Diffusion fine-tune for images of robots. The first run downloads
the published weights from Hugging Face and loads them in FP16. Start your prompt with
`nousr robot` to invoke the style.

## Generate an image

Set `MUXI_RENDER_DEVICE` to your assigned render node. Run from the repository
root with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/robo_diffusion_2_base/run.sh \
  --prompt 'nousr robot tending a rooftop garden at sunrise' \
  --negative-prompt 'blur, picture frame' --seed 42 \
  --output /outputs/robo_diffusion_2_base/garden.png
```

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and an empty negative prompt. Each 512 × 512 image uses 32 Euler
steps, guidance 5 and a CPU seed from 42 to 141. Scoring runs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model robo_diffusion_2_base
```
