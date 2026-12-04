# Lumina-Video f24R960

Generate 1248 × 704 video at 24 fps using the [author's f24F96R960 preset](https://github.com/Alpha-VLLM/Lumina-Video/tree/1910f80b11366c0bfb754b0c781068aae875c28e). The CUDA 12.4 launcher uses two A100s per worker. The first card runs Gemma and the denoiser, and the second runs tiled VAE decoding. The runner downloads the pinned Hugging Face checkpoints. Accept the [Gemma access terms](https://huggingface.co/google/gemma-2-2b) and set `HF_TOKEN` before the first run.

```bash
GPU_ID=0,1 bash tianyi/models/lumina_video/run.sh \
    --prompt "A small sailboat crosses a lake at sunrise" --seed 42 \
    --output outputs/sailboat.mp4
```

The archived VBench run used two independent two-card workers. All 15 videos decoded to 96 frames and the mean across 16 dimensions was **0.776082190553601**. The command below runs the same prompts and seeds on one two-card worker and then scores the outputs with the [shared VBench evaluator](../../../evaluation/vbench_t2v/).

```bash
GPU_ID=0,1 python3 evaluation/vbench_t2v/evaluate.py --model lumina_video
```
