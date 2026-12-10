# Wan2.1 I2V 480p Q4_K_M

The workflow runs 30 steps at guidance 5 and produces 49 frames at 832 × 480 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/tree/b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_i2v_480p_q4_k_m/run.sh --image /workspace/tianyi/models/wan21_i2v_480p_q4_k_m/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_480p_q4_k_m/sample.mp4
```

The 15 videos from `M000372-i2v-02` decoded successfully. The mean over the 10 VBench dimensions was **0.778129**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_i2v_480p_q4_k_m
```
