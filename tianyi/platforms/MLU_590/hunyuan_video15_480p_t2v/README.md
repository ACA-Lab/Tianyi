# HunyuanVideo 1.5 480p T2V on MLU590

Tencent's 480p checkpoint generates a video from a text prompt. The shared image downloads the checkpoint and its text and vision encoders from Hugging Face and ModelScope. The sampler produces 49 frames at 848 × 480 and 24 fps with 50 BF16 denoising steps. [Model and license](https://huggingface.co/tencent/HunyuanVideo-1.5/tree/9b49404b3f5df2a8f0b31df27a0c7ab872e7b038)

## Inference

The sampler offloads transformer blocks in groups of four. Native MLU attention processes 256 queries at a time using the full keys and values. The FP16 VAE decodes 256-pixel tiles with one-eighth overlap, then gathers them through CNCL.

```sh
bash tianyi/platforms/MLU_590/hunyuan_video15_480p_t2v/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/hunyuan_video15_480p_t2v/swimmer.mp4
```

## Evaluation

VBench checks the 49-frame output for each of the 15 fixed prompts and scores all 16 dimensions on MLU590. The archived mean was **0.765292**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_video15_480p_t2v
```
