# DGSpitzer Art Diffusion on MetaX C500

[DGSpitzer Art Diffusion](https://huggingface.co/DGSpitzer/DGSpitzer-Art-Diffusion/tree/a58069e63fe8c5d7645dea306d20061e9f8854ff)
is a Stable Diffusion checkpoint fine-tuned for stylized illustrations.
The C500 runner generates 704 × 704 images in FP16 with 20 Euler ancestral
steps, guidance 7 and a CPU generator. It uses the author’s negative prompt.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/dgspitzer_art_diffusion/run.sh \
  --prompt 'an illustration of a seaside town at sunset' --seed 42 \
  --output /outputs/seaside.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dgspitzer_art_diffusion
```
