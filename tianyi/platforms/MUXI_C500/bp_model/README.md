# BPModel on MetaX C500

BPModel is a Stable Diffusion model for anime-style illustrations. It uses
the [published text encoder, U-Net and VAE](https://huggingface.co/Crosstyan/BPModel).
The [author recommends](https://huggingface.co/Crosstyan/BPModel#usage)
the penultimate CLIP layer. This corresponds to `clip_skip=1` in Diffusers.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. The launcher
downloads the weights on first use. It generates a 512 × 512 image in
FP32 with 25 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/bp_model/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bp_model/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The [evaluation guide](../../../../evaluation/geneval/README.md#metax-c500)
includes the A100 command for the same CLIP layer.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bp_model
```
