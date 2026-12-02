# LTX 2.3 Fantasy Realism

Generate a clip on one A100. The archived run used 8 steps at guidance scale 4 to sample 17 frames at 576 × 320 and 24 fps. The style adapter runs at strength 1. [Model release](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Fantasy_Realism_Style_LoRa/tree/d554012de8e1ef87855a0e6bdb7802836d4d83a2) · [ComfyUI workflow](workflow.json)

```sh
bash tianyi/models/ltx23_fantasy_realism/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_fantasy_realism/sample.mp4
```

Run the full evaluation from the repository root. All 15 archived clips decoded successfully. The mean across the 16 VBench dimensions was **0.679875**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_fantasy_realism
```
