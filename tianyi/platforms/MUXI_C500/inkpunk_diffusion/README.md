# Inkpunk Diffusion on MetaX C500

Inkpunk Diffusion is a Stable Diffusion checkpoint for ink-drawn illustrations. C500 uses the A100 inference code and FP16 weights. The benchmark uses 512 × 512 output, 20 PNDM steps, guidance 7.5, an empty negative prompt, and a CUDA generator seeded per image. [Published checkpoint](https://huggingface.co/Envvi/Inkpunk-Diffusion/tree/b491aaca6d312daf751e76dbf2b3eedf8cb91c7b)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/inkpunk_diffusion/run.sh \
  --prompt 'nvinkpunk, a street market after a rainstorm' --seed 42 \
  --output /outputs/street-market.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.60625** on C500 and **0.5875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model inkpunk_diffusion
```
