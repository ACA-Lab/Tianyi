# MAGREF Wan2.1 I2V Q6_K on MetaX C500

MAGREF generates a video from a reference image. The shared A100 workflow
places the resized 512 × 512 image in both reference slots and uses the
Q6_K model with the LightX2V rank-32 LoRA. It generates 17 frames at
832 × 480 and 16 fps with four Euler steps, CFG 1 and shift 8.
[Model weights](https://huggingface.co/QuantStack/MAGREF_Wan2.1_I2V_14B-GGUF/tree/d65163aa71749c369e0fa675121614ae271de4b9) ·
[Workflow](../../../models/magref_wan21_i2v_q6_k/workflow.json)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/magref_wan21_i2v_q6_k/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/magref_wan21_i2v_q6_k/run.sh \
  --image /workspace/tianyi/models/magref_wan21_i2v_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/magref.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) scores ten
dimensions across the same 15 images, prompts and seeds as A100. The same
CPU scorer gave 0.84078 on C500 clips and 0.84022 on A100 clips.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model magref_wan21_i2v_q6_k
```
