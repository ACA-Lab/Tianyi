# Wan2.2 Animate Q6_K

The workflow runs 30 steps at guidance 1 and produces 33 frames at 480 × 832 and 16 fps. The evaluation used the MP4 written by ComfyUI. The sampler saw one A100. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-Animate-14B-GGUF/tree/33c51bb84d4e70ffc0d088aeb6068d40d9446fa3) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_animate_q6_k/run.sh --image /workspace/tianyi/models/wan22_animate_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_animate_q6_k/sample.mp4
```

The 15 videos from `M001648-i2v-04` decoded successfully. The mean over the 10 VBench dimensions was **0.747532451237077**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_animate_q6_k
```
