# LTXV 0.9.5 Q3_K_S

Generate 97 frames at 768 × 512 with 30 euler steps. ComfyUI saves an animated WebP at quality 90. The scoring pipeline decodes its RGB frames and encodes them at 24 fps in H.264. The archived sampler saw 1 A100 GPU. [Weights](https://huggingface.co/city96/LTX-Video-0.9.5-gguf/tree/bf43fb5d0e340b5791bdf217f785a418770d281b) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltxv_095_q3_k_s/run.sh --image /workspace/tianyi/models/ltxv_095_q3_k_s/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltxv_095_q3_k_s/sample.mp4
```

All 15 videos decoded. Their ten-dimension VBench I2V mean was **0.821534**. [Evaluation protocol and dataset](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltxv_095_q3_k_s
```
