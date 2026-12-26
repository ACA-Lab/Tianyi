# LTX-2 Hydraulic Press on MetaX C500

LTX-2 Hydraulic Press animates a conditioning image with a LoRA that simulates
objects being crushed. The workflow uses the LTX-2 19B FP8 checkpoint with BF16
sampling and decodes the image and audio latents in FP32 on the CPU. It
generates 121 frames at 576 × 320 and 24 fps using eight Euler ancestral CFG++
steps and CFG 4.

Select a render node and use the shared C500 image.

Example input · [bear.jpg](../../../models/ltx2_hydraulic_press/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_hydraulic_press/run.sh \
  --image /workspace/tianyi/models/ltx2_hydraulic_press/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_hydraulic_press/sample.mp4
```

The launcher downloads the public weights on first use.
[Hydraulic Press adapter](https://huggingface.co/kabachuha/ltx2-hydraulic-press/tree/8039a35f20c2133969ed32b92af397b5f36d81d6) · [LTX-2](https://huggingface.co/Lightricks/LTX-2) · [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_hydraulic_press
```

The evaluator generates a clip for each of the 15 frozen image–prompt pairs,
checks the frame count and scores the ten VBench I2V dimensions.
[Evaluation](../../../../evaluation/vbench_i2v/README.md)
