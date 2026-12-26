# MAGREF Wan2.1 I2V Q6_K on MLU590

[MAGREF](https://huggingface.co/QuantStack/MAGREF_Wan2.1_I2V_14B-GGUF/tree/d65163aa71749c369e0fa675121614ae271de4b9)
generates video from a prompt and reference images. The
[A100 workflow](../../../models/magref_wan21_i2v_q6_k/workflow.json) fills
both reference slots with the same image resized to 512 × 512. It uses
the rank-32 LightX2V LoRA, four Euler steps, the simple schedule, CFG 1 and
shift 8.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root.
The first run downloads the Q6_K checkpoint, LoRA and encoders from Hugging
Face. The output is a 17-frame MP4 at 832 × 480 and 16 fps.

Example input · [bear.jpg](../../../models/magref_wan21_i2v_q6_k/bear.jpg)

```bash
tianyi/platforms/MLU_590/magref_wan21_i2v_q6_k/run.sh \
  --image /workspace/tianyi/models/magref_wan21_i2v_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/magref_wan21_i2v_q6_k/sample.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15
images, prompts and seeds (42–56) as A100. The mean across ten dimensions
was **0.841396** on MLU590 and **0.840277** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model magref_wan21_i2v_q6_k
```
