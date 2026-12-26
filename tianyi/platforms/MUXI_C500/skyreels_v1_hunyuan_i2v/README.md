# SkyReels V1 Hunyuan I2V on MetaX C500

SkyReels V1 animates a reference image from a text prompt. This variant
uses two cards for classifier-free guidance, with FP8 weights for the
transformer and Llama text encoder and BF16 model tensors. Both platforms run
15 denoising steps with guidance 6 and embedded guidance 1, producing 49 frames
at 640 × 384 and 24 fps. [SkyReels weights](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-I2V/tree/6d876225d6d508acfbc456695886a730ac0ddd4f) · [HunyuanVideo-I2V components](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-I2V/tree/fb9d287ef02fe6d39f2e23df6dcec1294e6c28d2)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` and
`MUXI_SECOND_RENDER_DEVICE` to the two allocated render nodes. The launcher
fetches the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [reference.jpg](../../../models/skyreels_v1_hunyuan_i2v/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v1_hunyuan_i2v/run.sh \
  --image /workspace/tianyi/models/skyreels_v1_hunyuan_i2v/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

The evaluator uses the same 15 images, prompts and seeds as A100. The ten
VBench-I2V dimensions averaged **0.843631** on C500 and **0.882824** on A100.
[VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v1_hunyuan_i2v
```
