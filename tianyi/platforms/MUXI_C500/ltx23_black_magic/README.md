# LTX-2.3 Black Magic on MetaX C500

[Black Magic](https://huggingface.co/FuzzPuppy/LTX-2.3-Black-Magic-LoRA)
recovers shadow detail in underexposed video. The
[A100 workflow](../../../models/ltx23_black_magic/workflow.json) uses
[LTX-2.3 22B dev](https://huggingface.co/Lightricks/LTX-2.3) with the
distilled LoRA at 0.5 and Black Magic at 1. It runs eight Euler ancestral
CFG++ steps at CFG 1.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your allocated C500 render node. The launcher
downloads the checkpoint, both LoRAs and the
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) from Hugging Face.

The sampler reads `outputs/a100-trig.npz`. If you do not already have this
table, generate it once on an A100 and copy it to `outputs/` on the C500 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
```

Place a 17-frame, 576 × 320 video at 24 fps in `outputs/underexposed.mp4`.
Run from the repository root on C500.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_black_magic/run.sh \
  --video /outputs/underexposed.mp4 --output /outputs/restored.mp4
```

## Evaluation

The [DAVIS evaluation](../../../../evaluation/davis_underexposure/README.md)
compares five restored clips and their dark inputs against the clean originals.
It reports mean RGB PSNR and SSIM across the five clips.

```sh
python3 -m evaluation.davis_underexposure.evaluate_MUXIC500 --model ltx23_black_magic
```
