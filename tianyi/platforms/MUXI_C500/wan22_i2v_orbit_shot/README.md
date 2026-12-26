# Wan2.2 Orbit Shot on MetaX C500

Orbit Shot animates a reference image with camera motion. It applies the two
[Orbit Shot LoRAs](https://huggingface.co/ostris/wan22_i2v_14b_orbit_shot_lora/tree/7b637fe0079bbf4ac0f977ff2c58971b8835b9c7)
to the high- and low-noise experts of
[Wan2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74)
at strength 1. The launcher uses the shared C500 Docker image and downloads
both checkpoints from Hugging Face on the first run.

Set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository root.

Example input · [bear.jpg](../../../models/wan22_i2v_orbit_shot/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_i2v_orbit_shot/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_orbit_shot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/orbit-shot.mp4
```

The pipeline runs in BF16 with model CPU offload, 40 UniPC steps and guidance
3.5. It generates 81 frames at 16 fps. The input aspect ratio determines
the frame dimensions within the target area of 480 × 832.

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
uses the 15 official condition images and scores all ten dimensions on CPU.
The aligned C500 score was 0.792042, compared with 0.831133 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_orbit_shot
```
