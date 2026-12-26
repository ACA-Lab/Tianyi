# Wan 1.3B Motion Helper on MetaX C500

Motion Helper is a LoRA for text-to-video generation with Wan 1.3B.
The [A100 workflow](../../../models/wan_13b_motion_helper/workflow.json)
applies the rank-64 adapter at strength 1 with alpha 1. It uses 16 Euler
steps, guidance 5 and flow shift 5. Each 832 × 480 clip has 81 frames at
16 fps.

[Build the shared C500 image](../README.md#setup) and run from the repository
root. The launcher downloads the [epoch-10 checkpoint](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b/tree/4d8db25317335b4a0cfbefad9877b893f08dbc67),
[motion adapter](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b_motion_helper/tree/9a43ce2ecc58435e4158a2ddc5b6e5a91f7e3ff0)
and [text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d).

```sh
bash tianyi/platforms/MUXI_C500/wan_13b_motion_helper/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/motion.mp4
```

The [VBench comparison](../../../../evaluation/vbench_t2v/README.md) covers
15 general prompts. Both runs used FP16 for the transformer and text encoder
and BF16 for the VAE. The 16 dimensions averaged 0.352879 on A100 and
0.352561 on C500.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_13b_motion_helper
```
