# LongLive-RAG

The A100 run uses one GPU with the native BF16 latent-memory generator and LoRA. The short evaluation configuration decodes 24 latent frames into 93 frames at 832 × 480 and 16 fps. [Author code](https://github.com/qixinhu11/LongLive-RAG/tree/973884a3cd3ad4b314c3d4ab42274c52e7a0b22a) · [Checkpoints and settings](config.json)

```bash
bash tianyi/models/longlive_rag/run.sh --prompt "A person swimming in the ocean" \
    --output /outputs/generated.mp4
python3 evaluation/vbench_t2v/evaluate.py --model longlive_rag
```

The archived 16-dimension VBench score is **0.6769286360877116** across 15 frozen prompts. The score describes the short 24-latent-frame run. The author's longer configuration uses 120 latent frames.
