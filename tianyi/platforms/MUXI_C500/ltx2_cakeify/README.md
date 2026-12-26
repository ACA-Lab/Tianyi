# LTX-2 Cakeify on MetaX C500

Cakeify animates a still image as the subject turns into a cake. The workflow
adds `c4k3 cakeify it` to the prompt and uses the LTX-2 19B FP8 checkpoint
with the Cakeify adapter at strength 1.0 and the distilled LoRA at 0.5.
It samples in BF16 with eight Euler ancestral CFG++ steps and CFG 4.

Place an image in `outputs/` and run from the repository root with the shared
C500 image and an allocated render node.

```sh
tianyi/platforms/MUXI_C500/ltx2_cakeify/run.sh --image /outputs/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_cakeify/sample.mp4
```

The first run downloads the [Cakeify adapter](https://huggingface.co/kabachuha/ltx2-cakeify/tree/891f28b8d00317e3cbc4c590740e1d1c6c0d4a59),
[LTX-2 weights](https://huggingface.co/Lightricks/LTX-2) and
[Gemma encoder](https://huggingface.co/Comfy-Org/ltx-2). The output contains
121 frames at 576 × 320 and 24 fps with audio.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_cakeify
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
generates 15 clips and averages ten dimension scores. C500 scored **0.743102**
and A100 scored **0.762650**.
