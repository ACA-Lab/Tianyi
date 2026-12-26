# Wan2.1 I2V 720p with LightX2V on MLU590

[LightX2V](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-720P-StepDistill-CfgDistill-Lightx2v/tree/6a9f4d0873db54e8d54912abb473ec983383221b) animates a still image in four LCM steps with guidance 1. The first run downloads the rank-64 adapter and [Q3_K_S base](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae) from Hugging Face.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The [A100 workflow](../../../models/wan21_lightx2v_720p_step_cfg_distill/) fits the image to 163,840 pixels, then rounds both dimensions down to multiples of 16. It produces nine frames at 8 fps.

Example input · [bear.jpg](../../../models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_lightx2v_720p_step_cfg_distill/run.sh \
  --image /workspace/tianyi/models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mkv
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md#mlu590) uses 15 square images and seeds 42–56. Each 400 × 400 clip preserves the decoded WebP frames in FFV1.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_lightx2v_720p_step_cfg_distill
```

Scoring both sets of clips on the same MLU590 gave ten-dimension means of **0.718583** for the A100 clips and **0.719111** for the MLU590 clips. The earlier CPU score for the MLU590 clips was 0.717340.
