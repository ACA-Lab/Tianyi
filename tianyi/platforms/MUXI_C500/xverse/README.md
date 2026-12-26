# XVerse on MetaX C500

XVerse builds on FLUX.1-dev with a modulation adapter and transformer LoRA. This entry runs the text-to-image configuration used for GenEval, generating 768 × 768 images with 28 steps, BF16 weights, and a CUDA seed. The runner downloads the checkpoint, base, and vision encoder on first use. [XVerse weights](https://huggingface.co/ByteDance/XVerse/tree/50c5a98e589e1f02e51dc2610b9e3060fe4f0ebb) · [FLUX.1-dev files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [CLIP vision encoder](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/xverse/run.sh \
  --prompt "A small sailboat on a lake beneath snowy mountains" \
  --seed 42 --output /outputs/xverse.png
```

## Evaluation

The evaluator passes the original 100 GenEval text prompts with subject modulation disabled on both platforms. C500 and A100 each scored **0.86875**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xverse
```
