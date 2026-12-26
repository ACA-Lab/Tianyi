# Diffusers ZoeDepth ControlNet SDXL on Ascend 910B

The runner downloads [ControlNet](https://huggingface.co/diffusers/controlnet-zoe-depth-sdxl-1.0), SDXL and the FP16 VAE from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/diffusers_zoe_depth_sdxl/run.sh --image /workspace/tianyi/models/diffusers_zoe_depth_sdxl/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/room.png
```

For [COCO](https://cocodataset.org/#download) evaluation, run the first command on A100. Copy `outputs/diffusers_zoe_depth_sdxl/coco_person_control-ascend910b/conditions` to the same path on 910B and run the second command.

```bash
python3 -m evaluation.coco_person_control.evaluate_ascend910b --model diffusers_zoe_depth_sdxl --prepare-only
python3 -m evaluation.coco_person_control.evaluate_ascend910b --model diffusers_zoe_depth_sdxl
```
