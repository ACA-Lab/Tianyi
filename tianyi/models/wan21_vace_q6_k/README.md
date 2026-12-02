# Wan2.1 VACE 14B Q6_K

The workflow runs 4 steps at guidance 1 and produces 81 frames at 1280 × 720 and 16 fps. The evaluation used the MP4 written by ComfyUI. The archived ComfyUI process saw 2 A100 GPUs. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/tree/18432c8dcafd3170bc92ba933510b3bad440f3fe) · [Workflow](workflow.json)

```sh
bash tianyi/models/wan21_vace_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_vace_q6_k/sample.mp4
```

The 15 videos from `M001642-t2v-01` decoded successfully. The mean over the 16 VBench dimensions was **0.710022**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_vace_q6_k
```
