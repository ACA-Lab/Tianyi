# ControlNet 1.1 SD 1.5 Shuffle on MetaX C500

[ControlNet Shuffle](https://huggingface.co/lllyasviel/control_v11e_sd15_shuffle/tree/8cf275970f984acf5cc0fdfa537db8be098936a3) uses a shuffled image to guide the colors of a new scene. C500 and A100 run SD 1.5 in FP16 at 512 × 512 with 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Supply a shuffled RGB image as the condition. The first run downloads ControlNet from Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [bench.jpg](../../../models/controlnet_sd15_shuffle_coco25/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_shuffle_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_shuffle_coco25/bench.jpg \
  --prompt 'An oil painting of a park bench.' \
  --seed 42 --output /outputs/harbor.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) creates the shuffled conditions for 25 photos and compares their RGB histograms with the outputs. The mean Bhattacharyya coefficient was 0.943069 on C500 and 0.951824 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_shuffle_coco25
```
