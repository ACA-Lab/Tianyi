# Diffusers Depth ControlNet SDXL on MetaX C500

[Depth ControlNet](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0)
uses a relative depth map to guide the layout of an image generated from a
caption. C500 shares the [A100 pipeline](../../../models/diffusers_depth_sdxl/README.md)
with [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix).

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card.
The first run downloads the weights from Hugging Face.

Example input · [room-depth-control.png](../../../models/diffusers_depth_sdxl/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/diffusers_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/diffusers_depth_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/cyclist.png
```

Both platforms generate a 768 × 576 image in FP16 with 20 DPM-Solver
multistep iterations, guidance 7.5 and control strength 0.5.

## Evaluation

[Prepare the COCO depth maps](../../../../evaluation/coco_person_control/README.md)
on A100, then give the C500 host access to the same directory.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_depth_sdxl --conditions-dir /path/to/conditions
```
