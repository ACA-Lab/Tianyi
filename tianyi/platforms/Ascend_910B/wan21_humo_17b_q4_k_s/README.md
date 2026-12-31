# Wan2.1 HuMo 17B Q4_K_S on Ascend 910B

The [Q4_K_S model](https://huggingface.co/VeryAladeen/Wan2_1-HuMo_17B-GGUF) and [encoders](../../../models/wan21_humo_17b_q4_k_s/config.json) download on first use. One portrait and a prompt produce 33 frames at 832 × 480 and 25 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_humo_17b_q4_k_s/run.sh \
    --image /workspace/tianyi/models/wan21_humo_17b_q4_k_s/person.jpg \
    --prompt "A person looks toward the camera." --seed 42 --output /outputs/clip.mp4
```

[COCO Person15](../../../../evaluation/humo_coco_person_vbench/) uses 15 images and captions. The mean over nine VBench dimensions, excluding camera motion, was **0.832879** on 910B and **0.831589** on A100.

```bash
python3 -m evaluation.humo_coco_person_vbench.evaluate_ascend910b
```
