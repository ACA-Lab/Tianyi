# Wan2.2 T2V A14B Q4_K_M

The workflow runs 20 steps at guidance 3.5 and produces 57 frames at 1280 × 704 and 16 fps. The evaluation used the MP4 written by ComfyUI. The archived ComfyUI process saw 2 A100 GPUs. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF/tree/73eafba53a1a8f29254e4c77f92e74ea27d7cd6f) · [Workflow](workflow.json)

```sh
bash tianyi/models/wan22_t2v_a14b_q4_k_m/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b_q4_k_m/sample.mp4
```

The 15 videos from `M001654-t2v-02` decoded successfully. The mean over the 16 VBench dimensions was **0.657639**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_t2v_a14b_q4_k_m
```
