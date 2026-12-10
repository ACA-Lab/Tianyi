# Wan2.1 I2V FusionX Q6_K

The workflow runs 8 steps at guidance 1 and produces 121 frames at 1024 × 576 and 24 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_I2V_14B_FusionX-GGUF/tree/01e5e5ab8856b80a7a985b9b0230525c086beca2) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_i2v_fusionx_q6_k/run.sh --image /workspace/tianyi/models/wan21_i2v_fusionx_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_fusionx_q6_k/sample.mp4
```

The 15 videos from `M001643-i2v-09` decoded successfully. The mean over the 10 VBench dimensions was **0.7601207805704376**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_i2v_fusionx_q6_k
```
