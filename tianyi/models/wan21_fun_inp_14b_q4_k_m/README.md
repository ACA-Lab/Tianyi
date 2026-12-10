# Wan2.1 Fun InP 14B Q4_K_M

The run used one A100 and the Q4_K_M transformer with a reference image, 49 frames at 832 × 480 and 16 fps, 30 UniPC steps, CFG 5 and shift 5. It pipes the decoded RGB frames of the native lossy WebP into x264 with the fast preset and CRF 18. The ten-dimension score covers one of the five available quantizations with this 49-frame proxy. [Checkpoint](https://huggingface.co/city96/Wan2.1-Fun-14B-InP-gguf/tree/94fde0756da7443cff5902a610d59645144eaaf6) · [Scored ComfyUI graph](workflow.json)

Example input · [reference.jpg](reference.jpg)

```sh
bash tianyi/models/wan21_fun_inp_14b_q4_k_m/run.sh --image /workspace/tianyi/models/wan21_fun_inp_14b_q4_k_m/reference.jpg --prompt "A brown bear in the water with a fish in its mouth." --seed 42 --output /outputs/example.mp4
```

The 15 frozen fixtures scored **0.7422234142462558** on `vbench_i2v_macro_mean_10_proxy_49f_1of5`. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_fun_inp_14b_q4_k_m
```
