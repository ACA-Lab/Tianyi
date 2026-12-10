# LTX-Video 0.9.8 Distilled Q4_K_M

Animate a reference image with the 13B Q4_K_M checkpoint and Q8 T5 encoder on one A100. The first stage runs eight Euler ancestral steps at 768 × 512 with the request seed. The spatial upscaler and four-step tiled refinement use the workflow’s fixed refinement seed of 1252. The output contains 97 frames at 1280 × 852 and 24 FPS. [Checkpoint and VAE](https://huggingface.co/QuantStack/LTXV-13B-0.9.8-distilled-GGUF/tree/78b86e5a8fb04a3867296a35b83bf1d5c62927c4) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/ltxv_098_distilled_q4_k_m/run.sh --image /workspace/tianyi/models/ltxv_098_distilled_q4_k_m/bear.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/ltxv_098_distilled_q4_k_m/bear.mp4
```

The A100 run produced 15 decodable videos. The mean over the 10 VBench I2V dimensions was **0.8454879033397986**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model ltxv_098_distilled_q4_k_m
```
