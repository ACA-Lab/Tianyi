# Ligne Claire Anime Diffusion on MetaX C500

This Stable Diffusion checkpoint generates anime illustrations with clean outlines. C500 shares the A100 checkpoint, FP16 CLIP encoder, and sampling settings. It uses 512 × 512 output, 50 DDIM steps, guidance 7.5, and a CPU generator. The C500 runner uses eager attention in CLIP. [Ligne Claire weights](https://huggingface.co/breakcore2/ligne_claire_anime_diffusion/tree/0e89c2e14030f1afdc77b208e35aaf4a597238d9)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned model and CLIP components to the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ligne_claire_anime_diffusion/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The same 100 GenEval prompts produced mean category accuracies of **0.6875** on C500 and **0.69375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ligne_claire_anime_diffusion
```
