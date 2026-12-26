# Remade Electrify on MetaX C500

Remade Electrify applies an electricity effect to an image with a Wan2.1 I2V 14B LoRA. C500 shares the A100 workflow with the scaled FP8 base, 30 Euler steps, the simple schedule, guidance 6, shift 5 and LoRA strength 1. [Published adapter](https://huggingface.co/Remade-AI/Electrify/tree/73ca236b150e305913878c72a4c13f7e73edd6de) · [Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights and writes 49 frames at 832 × 480 and 16 fps.

Example input · [bear.jpg](../../../models/remade_electrify/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_electrify/run.sh \
  --image /workspace/tianyi/models/remade_electrify/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade-electrify.mp4
```

Evaluation uses the 15 frozen VBench-I2V image and prompt pairs. The same CPU evaluator scored C500 at 0.852581 and A100 at 0.854718 across ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_electrify
```
