# HunyuanVideo-tuxemons on MLU590

Tuxemons is a LoRA for HunyuanVideo that generates stylized clips from text. The shared image fetches the base checkpoint and LoRA from pinned Hugging Face revisions. The sampler adds the LoRA's trigger phrase and applies it at weight 1.2. [Base checkpoint](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773) · [Tuxemons LoRA](https://huggingface.co/a-r-r-o-w/HunyuanVideo-tuxemons/tree/e61e5eae8ce135e203d102287691299bffa0d381)

## Inference

The BF16 transformer and FP16 text encoders and tiled VAE take turns on MLU590. The default sampler takes 30 steps and writes a 768 × 768 MP4 with 33 frames at 15 fps.

```sh
bash tianyi/platforms/MLU_590/hunyuanvideo_tuxemons/run.sh \
  --prompt 'a penguin walking in snow' --seed 42 \
  --output /outputs/hunyuanvideo_tuxemons/penguin.mp4
```

## Evaluation

VBench generates clips for 15 fixed prompts and averages 16 scoring dimensions on MLU590. The archived average was **0.605584**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuanvideo_tuxemons
```
