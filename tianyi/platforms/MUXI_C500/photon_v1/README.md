# Photon v1 on MetaX C500

Photon v1 is a Stable Diffusion 1.5 checkpoint for photorealistic images.
C500 uses the A100 loader with the same checkpoint and CLIP files.
Both use FP16, 512 × 512 output, 20 Euler steps, and guidance 7.5.
[Photon v1 checkpoint](https://huggingface.co/digiplay/Photon_v1/tree/2a69e441dec59606d4e092a6791d78399c555451) · [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/photon_v1/run.sh \
  --prompt 'a photo of sunlight on an old brick staircase' --seed 42 \
  --output /outputs/photon_v1/staircase.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.76875** and A100 scored **0.76250**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model photon_v1
```
