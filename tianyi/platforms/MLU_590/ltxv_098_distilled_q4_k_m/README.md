# LTX-Video 0.9.8 Distilled Q4_K_M (M001634)

The [shared workflow](../../../models/ltxv_098_distilled_q4_k_m/workflow.json) uses the 13B Q4_K_M checkpoint and Q8 T5 encoder. Refinement keeps its fixed seed of 1252. MLU guide attention processes queries in blocks while keeping the original keys, values, and mask.

```bash
bash tianyi/platforms/MLU_590/ltxv_098_distilled_q4_k_m/run.sh --image /outputs/reference.jpg --prompt 'A bear in the water' --output /outputs/ltxv.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_098_distilled_q4_k_m
```

The archive contains 97 frames per clip at 1280 × 852 and 24 fps. The MLU590 VBench I2V macro mean was **0.8434183019538735** over ten dimensions.
