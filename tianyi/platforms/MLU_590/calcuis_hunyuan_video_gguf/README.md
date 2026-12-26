# Calcuis HunyuanVideo Q6_K on MLU590

[Calcuis](https://huggingface.co/calcuis/hunyuan-gguf/tree/b7a7788d903c6b48265adc6f826e952b822c06ac) packages the HunyuanVideo text-to-video transformer as a Q6_K GGUF. The [A100 workflow](../../../models/calcuis_hunyuan_video_gguf/workflow.json) uses 20 Euler steps, the simple schedule, shift 7 and guidance 6. Each clip has 73 frames at 512 × 512 and 24 fps.

## Inference

The launcher downloads the transformer, both text encoders and the VAE from [pinned Hugging Face revisions](../../../models/calcuis_hunyuan_video_gguf/config.json). MLU attention uses the same BF16 rounding as PyTorch 2.6 on A100. The launcher decodes the animated WebP in frame order and writes an H.264 MP4.

```sh
bash tianyi/platforms/MLU_590/calcuis_hunyuan_video_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_hunyuan_video_gguf/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos with seeds 42–56. The mean over 16 dimensions was **0.668501** on MLU590 and **0.660899** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model calcuis_hunyuan_video_gguf
```
