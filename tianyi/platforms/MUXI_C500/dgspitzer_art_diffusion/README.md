# DGSpitzer Art Diffusion on MetaX C500

DGSpitzer Art Diffusion is a Stable Diffusion checkpoint fine-tuned for stylized illustrations. C500 uses the A100 inference entry point, loading the same FP16 model and sampling at 512 × 512 with 50 PNDM steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/DGSpitzer/DGSpitzer-Art-Diffusion/tree/a58069e63fe8c5d7645dea306d20061e9f8854ff)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dgspitzer_art_diffusion/run.sh \
  --prompt 'an illustration of a seaside town at sunset' --seed 42 \
  --output /outputs/seaside.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.6000** on C500 and **0.58125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dgspitzer_art_diffusion
```
