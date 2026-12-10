# Wan2.2 I2V A14B Q6_K

The workflow runs 40 steps at guidance 3.5 and produces 81 frames at 832 × 480 and 16 fps. The evaluation used the MP4 written by ComfyUI. The archived ComfyUI process saw 2 A100 GPUs. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/tree/6c6717459277b9cd1f72579d78a0fd62a79e57dc) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_i2v_a14b_q6_k/run.sh --image /workspace/tianyi/models/wan22_i2v_a14b_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_i2v_a14b_q6_k/sample.mp4
```

The 15 videos from `M001652-i2v-02` decoded successfully. The mean over the 10 VBench dimensions was **0.851489**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_a14b_q6_k
```
