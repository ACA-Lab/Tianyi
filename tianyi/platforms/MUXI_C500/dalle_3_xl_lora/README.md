# DALL-E 3 XL LoRA on MetaX C500

DALL-E 3 XL is an SDXL LoRA that Tianyi runs on Juggernaut XL v5. C500 shares the A100 weights and sampling configuration, using FP16, 512 × 512 output, 50 Euler steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. [Published LoRA](https://huggingface.co/ehristoforu/dalle-3-xl/tree/0259dcae0aeaaa6704368d447baaebc89387a707) · [Juggernaut XL v5](https://huggingface.co/RunDiffusion/Juggernaut-XL-v5/tree/ad47d684ce9eb77aa07c6a7f8c201e9779326df9)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned base, LoRA, and configuration from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/dalle_3_xl_lora/run.sh \
  --prompt 'a watercolor illustration of a library built inside a tree' \
  --seed 42 --output /outputs/library.png
```

## Evaluation

Both platforms scored **0.8250** mean category accuracy on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dalle_3_xl_lora
```
