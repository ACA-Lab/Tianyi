# LTX 2.3 10Eros v1.2 GGUF (M002146)

The [shared workflow](../../../models/ltx_10eros_v1_2_gguf/workflow.json) uses the Q4_K_M transformer and the LTX 2.3 Dev VAEs. It samples 30 steps and exports 97 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx_10eros_v1_2_gguf/run.sh --image /outputs/reference.jpg --prompt 'A castle above the clouds' --output /outputs/ltx-10eros.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_10eros_v1_2_gguf
```

Archived MLU590 VBench I2V macro mean **0.7550783850730136** over ten dimensions.
