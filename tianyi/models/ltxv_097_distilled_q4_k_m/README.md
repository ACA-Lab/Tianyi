# LTXV 0.9.7 Distilled Q4_K_M

The workflow runs eight Euler ancestral steps at guidance 1 and conditions on a single RGB image. The LTX conditioning node uses 25 fps. The archived encoder writes the 97 generated frames as a 768 × 512 H.264 MP4 at 24 fps, CRF 18. [GGUF checkpoint](https://huggingface.co/wsbagnsv1/ltxv-13b-0.9.7-distilled-GGUF/tree/2c526d7097e73fb5a94a2537efdc5488aee2c16d) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/ltxv_097_distilled_q4_k_m/run.sh --image /workspace/tianyi/models/ltxv_097_distilled_q4_k_m/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/ltxv_097_distilled_q4_k_m/sample.mp4
```

The original 15-video run used three A100 workers, one GPU per clip. It scored **0.812328048823798** across ten VBench I2V dimensions. [Evaluation protocol and dataset](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model ltxv_097_distilled_q4_k_m
```
