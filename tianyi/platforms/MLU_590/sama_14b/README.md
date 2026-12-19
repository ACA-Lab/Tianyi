# SAMA-14B on MLU590

[SAMA](https://github.com/Cynthiazxy123/SAMA) edits a video from a text instruction. It conditions a Wan 2.1 model on the source frames. The sampler uses 50 steps, guidance 5 and tiled decoding on one MLU590.

## Inference

Place a short clip at `outputs/source.mp4`. The first run downloads [SAMA-14B](https://huggingface.co/syxbb/SAMA-14B) and [Wan 2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). The output keeps the source frame rate and uses up to 49 frames.

```sh
bash tianyi/platforms/MLU_590/sama_14b/run.sh --source /outputs/source.mp4 \
    --prompt 'Replace the mug with a red flower.' --seed 42 --output /outputs/edited.mp4
```

## Evaluation

```sh
python3 evaluation/sama_reco_bench/evaluate_MLU590.py --model sama_14b
```

The A100 and MLU590 runs use the same 20 [ReCo-Bench](https://huggingface.co/datasets/HiDream-ai/ReCo-Bench) clips, five each for addition, removal, replacement and style transfer. CLIP ViT-L/14 scores eight frames per edit on CPU. The mean frame-to-text cosine similarity and per-task scores are in `outputs/sama_reco_bench-mlu590/clip_alignment.json`.
