# ModelScope DAMO Text-to-Video on MLU590

This text-to-video checkpoint uses ModelScope 1.4.2 and its native DDIM sampler. It generates 16 frames at 256 × 256 with 50 steps and guidance 9, then writes an MPEG-4 clip at 8 FPS. The text encoder and VAE move to the MLU when needed. [Checkpoint](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis/tree/be1226886fc784c82239d75da687258d78cfd3bd)

```bash
bash tianyi/platforms/MLU_590/modelscope_damo_t2v_native/run.sh --prompt 'A red fox walking beside a mountain lake' --seed 42 --output /outputs/modelscope-damo/fox.mp4
```

The 15-prompt VBench T2V run averaged **0.604266** on MLU590 and **0.633095** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model modelscope_damo_t2v_native
```
