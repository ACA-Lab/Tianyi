# Cats Musical Diffusion on MetaX C500

[Cats Musical Diffusion](https://huggingface.co/dallinmackay/Cats-Musical-diffusion)
is a Stable Diffusion checkpoint for generating illustrations of cats.
The C500 runner generates 512 × 512 images in FP16 with 45 Euler steps,
guidance 5 and the MACA runtime’s A100-compatible random number generator.

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/cats_musical_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cats_musical_diffusion
```
