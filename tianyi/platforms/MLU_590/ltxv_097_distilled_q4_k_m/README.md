# LTX-Video 0.9.7 Distilled Q4_K_M (M002254)

The [shared workflow](../../../models/ltxv_097_distilled_q4_k_m/workflow.json) conditions at 25 fps and generates 97 frames at 768 × 512. FFmpeg 4.4.2 exports the PNG sequence as H.264 at 24 fps and CRF 18.

```bash
bash tianyi/platforms/MLU_590/ltxv_097_distilled_q4_k_m/run.sh --image /outputs/reference.jpg --prompt 'A bear in the water' --output /outputs/ltxv.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_097_distilled_q4_k_m
```

Archived MLU590 VBench I2V macro mean **0.8329385154499533** over ten dimensions.
