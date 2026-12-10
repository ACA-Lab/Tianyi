# Wan2.1 I2V 720p Q3_K_S

The workflow runs 30 steps at guidance 5 and produces 49 frames at 720 × 1280 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_i2v_720p_q3_k_s/run.sh --image /workspace/tianyi/models/wan21_i2v_720p_q3_k_s/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_720p_q3_k_s/sample.mp4
```

The 15 videos from `M000373-i2v-04` decoded successfully. The mean over the 10 VBench dimensions was **0.833193**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_i2v_720p_q3_k_s
```
