# Diffusers Depth ControlNet SDXL

Generate a 768 × 576 image from a caption and a relative depth map. The single-A100 run used the FP16 ControlNet, the SDXL FP16 VAE fix, 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 0.5. [ControlNet](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0/tree/17bb97973f29801224cd66f192c5ffacf82648b4) · [VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)

Example input · [room-depth-control.png](room-depth-control.png)

```sh
bash tianyi/models/diffusers_depth_sdxl/run.sh --image /workspace/tianyi/models/diffusers_depth_sdxl/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/cyclist.png
python3 evaluation/coco_person_control/evaluate.py --model diffusers_depth_sdxl
```

Mean RGB-caption CLIP cosine was **0.262487181276083** across 100 COCO validation photographs conditioned on MiDaS depth. [Evaluation](../../../evaluation/coco_person_control)
