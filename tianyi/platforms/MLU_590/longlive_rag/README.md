# LongLive-RAG on MLU590

LongLive-RAG extends Wan2.1 1.3B with a latent memory that retrieves frames from earlier blocks. The shared benchmark settings produce 93 frames at 832 × 480 and 16 fps. Denoising runs in BF16 on MLU590, and the rotary position calculations retain the author's FP64 precision on the CPU.

The launcher downloads the pinned [LongLive-RAG checkpoints](https://huggingface.co/qixinhu11/LongLive-RAG/tree/aaafe325726e0204ada9d1f019356fde97e08c2e) and [Wan2.1 text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a).

```sh
tianyi/platforms/MLU_590/longlive_rag/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/longlive.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model longlive_rag
```

Evaluation writes the 16-dimension mean for 15 frozen prompts to `outputs/longlive_rag/vbench-t2v15-mlu590/vbench_metrics.json`.
