# Chilled Remix v2 on MetaX C500

Chilled Remix v2 is a Stable Diffusion 1.5 checkpoint for text-to-image
generation. C500 uses the A100 loader with the same checkpoint and CLIP files.
Both platforms use FP16, 512 × 512 output, 20 KDPM2 Ancestral steps, and guidance 7.5.
[Published checkpoint](https://huggingface.co/sazyou-roukaku/chilled_remix/tree/65baca89a69b349ce6d477e60ba497e718ba0ea1) · [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

## Inference

```sh
bash tianyi/platforms/MUXI_C500/chilled_remix/run.sh \
  --prompt 'a photograph of a bicycle beside a rain-soaked wall' --seed 42 \
  --output /outputs/chilled_remix/bicycle.png
```

## Evaluation

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.75000** and A100 scored **0.73750**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chilled_remix
```
