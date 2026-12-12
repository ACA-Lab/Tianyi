# Wan2.1 VACE 14B Q6_K

The workflow runs 4 steps at guidance 1 and produces 81 frames at 1280 × 720 and 16 fps. The evaluation used the MP4 written by ComfyUI. The sampler runs on one A100. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/tree/18432c8dcafd3170bc92ba933510b3bad440f3fe) · [Workflow](workflow.json)

```sh
bash tianyi/models/wan21_vace_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_vace_q6_k/sample.mp4
```

With TF32 disabled in the sampler, the 15 videos scored **0.710368** across the 16 [VBench dimensions](../../../evaluation/vbench_t2v/README.md).

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_vace_q6_k
```
