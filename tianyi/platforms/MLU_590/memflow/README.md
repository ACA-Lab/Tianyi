# MemFlow on MLU590

MemFlow generates video with the Wan2.1 1.3B model and a flowing attention cache. This entry uses the 30-latent-frame setting from the benchmark, producing 117 frames at 832 × 480 and 16 fps. The launcher downloads the pinned [MemFlow base checkpoint and LoRA](https://huggingface.co/KlingTeam/MemFlow/tree/c41043fd7df4576e62603d3eb40b25aaa5542022) and [Wan2.1 text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a).

```sh
tianyi/platforms/MLU_590/memflow/run.sh \
  --prompt "A tram crosses an empty street at dawn" \
  --seed 42 --output /outputs/memflow.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model memflow
```

Evaluation writes the 16-dimension mean for the 15 frozen prompts to `outputs/memflow/vbench-t2v15-mlu590/vbench_metrics.json`.
