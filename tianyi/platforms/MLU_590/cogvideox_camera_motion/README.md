# CogVideoX1.5 Prompt Camera Motion on MLU590

[NimVideo’s LoRA](https://huggingface.co/NimVideo/cogvideox1.5-5b-prompt-camera-motion/tree/9e2172c0d6fe58d209b65dc81da485061d9a078c)
lets a prompt control camera movement around the subject in a reference image.
The [A100 configuration](../../../models/cogvideox_camera_motion/config.json)
uses LoRA scale 1, 50 DDIM steps and guidance 6. Each clip has 81 frames at
1360 × 768 and 8 fps.

## Inference

The runner downloads
[CogVideoX1.5-5B-I2V](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V/tree/46c90528707aebbe69066390b4fe7e7d24c9c2a4)
and the LoRA from Hugging Face. It resizes the image with Lanczos and moves
layers to MLU590 as needed for BF16 inference. The CPU prepares the rotary
embeddings and supplies the seeded noise.

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bear.jpg](../../../models/cogvideox_camera_motion/bear.jpg)

```bash
tianyi/platforms/MLU_590/cogvideox_camera_motion/run.sh \
  --image /workspace/tianyi/models/cogvideox_camera_motion/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/car.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) runs the same 15 images
and prompts as A100 with seeds 42–56. It scores the clips on MLU590 across
all ten dimensions and reports their mean.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cogvideox_camera_motion
```
