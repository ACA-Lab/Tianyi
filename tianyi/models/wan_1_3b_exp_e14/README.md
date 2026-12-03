# Wan 1.3B Experimental E14

Use the experiment's epoch-14 transformer with the Wan2.1 1.3B pipeline. The A100 run used BF16 throughout, model CPU offload, 16 steps and CFG 4.5. Each prompt produced a 17-frame, 832 × 480 video at 8 FPS. [Checkpoint](https://huggingface.co/NSFW-API/NSFW_Wan_1.3b/tree/4d8db25317335b4a0cfbefad9877b893f08dbc67) · [Sampling settings](config.json)

```bash
bash tianyi/models/wan_1_3b_exp_e14/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/wan_1_3b_exp_e14/swimmer.mp4
```

The mean across all 16 VBench dimensions was **0.672002** on the 15 archived videos. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan_1_3b_exp_e14
```
