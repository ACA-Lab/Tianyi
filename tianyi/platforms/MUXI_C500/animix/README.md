# Animix on MetaX C500

Animix is a Stable Diffusion 1.5 checkpoint for anime-style illustrations.
C500 uses the A100 loader with the same checkpoint and CLIP files.
Both use FP16, 512 × 512 output, 20 PNDM steps, and guidance 7.5.
[Animix checkpoint](https://huggingface.co/OedoSoldier/animix/tree/f6ced700cf89d8f1e61906b6c10089a0985ac9c4) · [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/animix/run.sh \
  --prompt 'an anime illustration of a street lined with cherry trees' --seed 42 \
  --output /outputs/animix/cherry_trees.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.73750**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animix
```
