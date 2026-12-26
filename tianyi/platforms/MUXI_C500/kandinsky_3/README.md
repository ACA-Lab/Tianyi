# Kandinsky 3 on MetaX C500

Kandinsky 3 uses a T5 text encoder, a diffusion U-Net and a MoVQ decoder
to generate images from prompts. The [A100 loader](../../../models/kandinsky_3/infer.py)
downloads the [FP16 weights](https://huggingface.co/kandinsky-community/kandinsky-3/tree/bf79e6c219da8a94abb50235fdc4567eb8fb4632)
on first use. C500 runs the seven full-resolution GroupNorm layers of the
decoder on CPU in FP16.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner generates one 512 × 512 image in 50 DDPM steps with guidance 7.5
and an empty negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/kandinsky_3/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kandinsky_3
```
