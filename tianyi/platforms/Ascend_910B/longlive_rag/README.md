# LongLive-RAG on Ascend 910B

The runner downloads [LongLive-RAG](https://huggingface.co/qixinhu11/LongLive-RAG) and [Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The 24 latent frames decode to 93 frames at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/longlive_rag/run.sh --prompt 'A person swimming in the ocean' --output /outputs/swimmer.mp4
```

Evaluate the 15 [VBench prompts](../../../../evaluation/vbench_t2v/).

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model longlive_rag
```
