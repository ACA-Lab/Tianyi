# Ziyaad30 Pyramid-Flow SD3 on Ascend 910B

The [384p checkpoint](https://huggingface.co/Ziyaad30/Pyramid-Flow-sd3/tree/f5b42aacaee5aed51b2e908bd2cf79df029a4ca8) uses BF16 and sequential CPU offload on one 910B. Each clip has 121 frames at 640 × 384 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ziyaad_pyramid_flow_sd3/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/ziyaad_pyramid_flow_sd3.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ziyaad_pyramid_flow_sd3 --expected-frames 121
```

The 15 [VBench](../../../../evaluation/vbench_t2v/) prompts scored **0.720551** across 16 dimensions.

Powered by Stability AI. [Model license](https://huggingface.co/Ziyaad30/Pyramid-Flow-sd3/blob/f5b42aacaee5aed51b2e908bd2cf79df029a4ca8/LICENSE.md)
