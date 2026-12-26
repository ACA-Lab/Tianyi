# Diffusers ZoeDepth ControlNet SDXL on MetaX C500

This ControlNet guides SDXL with a depth map and a caption. The
[shared pipeline](../../../models/diffusers_zoe_depth_sdxl/config.json)
uses FP16, 50 DPM-Solver Multistep steps, guidance 7.5 and ControlNet
strength 0.55. It produces a 768 × 576 image.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The first run downloads [ControlNet][control], [SDXL][base] and the [FP16 VAE][vae] from Hugging Face. Use a reversed grayscale depth map.

Example input · [room-depth-control.png](../../../models/diffusers_zoe_depth_sdxl/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/diffusers_zoe_depth_sdxl/run.sh \
  --image /workspace/tianyi/models/diffusers_zoe_depth_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/diffusers_zoe_depth_sdxl/cyclist.png
```

## Evaluation

Follow the [COCO preparation steps](../../../../evaluation/coco_person_control/README.md)
to create the 100 ZoeDepth maps on A100. Mount that same directory on the
C500 host. The evaluator uses the original captions and seeds 42–141.

```sh
python3 -m evaluation.coco_person_control.evaluate_MUXIC500 \
  --model diffusers_zoe_depth_sdxl --conditions-dir /path/to/conditions
```

[control]: https://huggingface.co/diffusers/controlnet-zoe-depth-sdxl-1.0/tree/da3ed44922f9d6a0281d514cac7cc11a7555b076
[base]: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c
[vae]: https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd
