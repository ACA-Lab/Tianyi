# NeverEnding Dream 1.22 on MetaX C500

NeverEnding Dream is a Stable Diffusion 1.5 model for portraits and fantasy
scenes. The 1.22 checkpoint includes its own VAE.

C500 uses the [A100 settings](../../../models/never_ending_dream_1_22/config.json)
for FP16 inference at 512 × 512 with 20 PNDM steps and guidance 7.5.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node and run from the
repository root. The shared C500 image downloads the
[checkpoint](https://huggingface.co/Lykon/NeverEnding-Dream/tree/239d0482dc703082d1b2b1a7b6051790ecd6d28c),
[CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)
and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/v1-inference.yaml)
on first use.

```sh
bash tianyi/platforms/MUXI_C500/never_ending_dream_1_22/run.sh \
  --prompt 'a stone cottage by a lake at sunrise' --seed 42 \
  --output /outputs/never_ending_dream_1_22/cottage.png
```

## Evaluation

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with GPU seeds 42–141.

C500 scored 0.8 (80/80 single-object and 12/20 two-object prompts).
A100 scored 0.775 (80/80 single-object and 11/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model never_ending_dream_1_22
```
