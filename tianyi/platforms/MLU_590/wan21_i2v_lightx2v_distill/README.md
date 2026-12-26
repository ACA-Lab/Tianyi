# Wan2.1 I2V LightX2V Step Distill on MLU590

The [LightX2V rank-64 adapter](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-480P-StepDistill-CfgDistill-Lightx2v/tree/fef288b326f4fed6d2983b9800c35363da31fcfe) animates an image with [Wan2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279) in four DMD2 steps. The [shared settings](../../../models/wan21_i2v_lightx2v_distill/config.json) use adapter strength 1, guidance 1 and shift 5. The 480p preset preserves the input aspect ratio. A square image gives 81 frames at 624 × 624 and 16 fps.

## Inference

Build the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The first run downloads both checkpoints from Hugging Face. The MLU processes one transformer block at a time while the host holds the other weights.

Example input · [bear.jpg](../../../models/wan21_i2v_lightx2v_distill/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_i2v_lightx2v_distill/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_lightx2v_distill/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_lightx2v_distill/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. The ten-dimension mean was **0.806302** on MLU590 and **0.783393** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_lightx2v_distill
```
