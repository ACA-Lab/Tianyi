# Cosmos 7B Video2World FP8

Run the 7B Video2World transformer and OldT5 encoder in FP8 with the BF16 VAE. The graph uses 20 res_multistep steps, Karras scheduling and CFG 6.5. Each clip contains 49 frames at 704 × 704 and 24 FPS. The archived run used one A100. [Checkpoint](https://huggingface.co/calcuis/cosmos/tree/810eab47a39a26b0c2fdd4c737024f4682b8e9ec) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/cosmos_7b_video2world_fp8/run.sh --image /workspace/tianyi/models/cosmos_7b_video2world_fp8/bear.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/cosmos_7b_video2world_fp8/bear.mp4
```

All 15 videos decoded. The mean across 10 VBench dimensions was **0.728386**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model cosmos_7b_video2world_fp8
```
