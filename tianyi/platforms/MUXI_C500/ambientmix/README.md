# AmbientMix on MetaX C500

AmbientMix is a Stable Diffusion 1.5 checkpoint for generating illustrations
and photographs from text. C500 uses the A100 loader with the same checkpoint
and CLIP files, FP16 inference, 512 × 512 output, 20 PNDM steps, and guidance 7.5.
[AmbientMix checkpoint](https://huggingface.co/OedoSoldier/ambientmix/tree/5d9b3c9b7e015133f37666e9ab516be16a3b3681) · [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/ambientmix/run.sh \
  --prompt 'a sunlit room with a green armchair' --seed 42 \
  --output /outputs/ambientmix/armchair.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.68125** and A100 scored **0.66875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ambientmix
```
