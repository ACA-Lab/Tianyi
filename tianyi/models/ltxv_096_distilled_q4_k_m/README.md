# LTXV 0.9.6 Distilled Q4_K_M

Generate 97 frames at 1216 × 704 with 8 lcm steps. ComfyUI saves an animated WebP at quality 95. The scoring pipeline decodes its RGB frames and encodes them at 24 fps in H.264. The archived sampler saw 2 A100 GPUs. [Weights](https://huggingface.co/city96/LTX-Video-0.9.6-distilled-gguf/tree/f5ccd5ad1821ff03addbb1bc97a9f0829adc1026) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltxv_096_distilled_q4_k_m/run.sh --image /workspace/tianyi/models/ltxv_096_distilled_q4_k_m/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltxv_096_distilled_q4_k_m/sample.mp4
```

All 15 videos decoded. Their ten-dimension VBench I2V mean was **0.869409**. [Evaluation protocol and dataset](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltxv_096_distilled_q4_k_m
```
