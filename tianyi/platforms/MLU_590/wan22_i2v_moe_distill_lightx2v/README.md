# Wan2.2 I2V MoE Distill on MLU590

[LightX2V’s distilled Wan2.2](https://huggingface.co/lightx2v/Wan2.2-I2V-A14B-Moe-Distill-Lightx2v/tree/82511686812c99b6f307b975cbd57173e031feb9/distill_models) animates a reference image in four steps. The high-noise expert runs the first two steps and the low-noise expert finishes the clip. Both platforms use [the same settings](../../../models/wan22_i2v_moe_distill_lightx2v/config.json) with guidance 1 and shift 5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once per cache. The first run downloads both experts, the text encoder, tokenizer and VAE from Hugging Face. The MLU processes one transformer block at a time in BF16 and keeps the VAE on the card.

Example input · [bear.jpg](../../../models/wan22_i2v_moe_distill_lightx2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan22_i2v_moe_distill_lightx2v/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_moe_distill_lightx2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads 15 image and prompt pairs. The square inputs produce 960 × 960 clips with 81 frames at 16 fps. The CPU scorer averages ten dimensions. MLU590 scored **0.772729** and A100 scored **0.753343**.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_moe_distill_lightx2v
```
