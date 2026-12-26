# Remade Car Chase on MetaX C500

Remade Car Chase animates a reference image with a LoRA for Wan2.1 I2V 14B. Both platforms use the same scaled FP8 base, 30 Euler steps, the simple schedule, guidance 6, shift 5 and LoRA strength 1. [Published adapter](https://huggingface.co/Remade-AI/Car-chase/tree/93b9df5cd86aefe65f79d6d1a449bbe05229a9cd) · [Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and writes 49 frames at 832 × 480 and 16 fps.

Example input · [bear.jpg](../../../models/remade_car_chase/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_car_chase/run.sh \
  --image /workspace/tianyi/models/remade_car_chase/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade-car-chase.mp4
```

The benchmark uses the 15 original VBench-I2V image and prompt pairs verbatim. The same CPU evaluator gave C500 0.798832 and A100 0.818410 across the ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_car_chase
```
