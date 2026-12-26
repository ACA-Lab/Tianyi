# Wan2.1 FusionX VACE FP8

This Wan2.1 VACE checkpoint animates a reference image from a text prompt.
Both platforms use 20 UniPC steps, simple scheduling, guidance 5 and shift 5.
The workflow writes 53 frames at 832 × 480 and 16 fps. It uses the FP8 checkpoint
with FP16 denoising and a BF16 VAE. [Published checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE/tree/600d23880cccace571c9f8d03bb884c3066890ea)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The
launcher downloads the weights on first use.

Example input · [bear.jpg](../../../models/wan21_fusionx_vace_fp8/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_fusionx_vace_fp8/run.sh \
  --image /workspace/tianyi/models/wan21_fusionx_vace_fp8/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/fusionx-vace.mp4
```

The evaluation uses 15 frozen reference images, prompts and seeds. It scores
H.264 videos encoded with CRF 23 using the ten VBench I2V dimensions on CPU.
The aligned scores were 0.856164 on C500 and 0.819910 on A100.
[Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fusionx_vace_fp8
```
