# Remade Deflate

Remade Deflate animates a reference image using a Wan2.1 I2V 14B LoRA. This entry uses the same scaled FP8 checkpoint, center-cropped CLIP vision input, 30 Euler steps, simple schedule, guidance 6 and shift 5 as the A100 run. [Adapter](https://huggingface.co/Remade-AI/Deflate/tree/ff78a3a46e3bd9f028e50e6d79fbd7649a3036fc) · [Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher downloads the weights on first use.

Example input · [bear.jpg](../../../models/remade_deflate/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_deflate/run.sh \
  --image /workspace/tianyi/models/remade_deflate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade-deflate.mp4
```

The result has 33 frames at 480 × 320 and 8 fps. The separate VBench-I2V evaluator uses the same 15 prompts, reference images and seeds. The archived ten-dimension means were 0.765166 on C500 and 0.765290 on A100. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_deflate
```
