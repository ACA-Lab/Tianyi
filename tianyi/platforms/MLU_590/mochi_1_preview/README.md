# Mochi 1 Preview on MLU590

Genmo's Mochi 1 Preview generates video from text. The runner downloads the FP32 checkpoint from a pinned ModelScope revision and uses sequential CPU offload, tiled VAE decoding, and BF16 autocast on one MLU590. The archived run used 64 steps and guidance 4.5. Each 84-frame request produced 79 decoded frames at 848 × 480 and 30 FPS. [Model card](https://huggingface.co/genmo/mochi-1-preview) · [Weights](https://modelscope.cn/models/genmo/mochi-1-preview)

```sh
bash tianyi/platforms/MLU_590/mochi_1_preview/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi_1_preview/sample.mp4
```

The 15-prompt VBench T2V run scored **0.710320** on MLU590 and **0.683790** on A100, averaged over all 16 dimensions. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model mochi_1_preview
```
