# VideoCoF on MLU590

[VideoCoF](https://github.com/knightyxp/VideoCoF) edits a source video from a text instruction. The fast pipeline loads Wan2.1 T2V 14B, merges FusionX and VideoCoF at strength 1, then takes four UniPC steps in BF16. One MLU590 runs the denoiser. The CPU handles the double-precision rotary embeddings and the small UniPC linear solve.

## Inference

Place the input in `outputs/source.mp4`. The [shared image](../../../../dockerfiles/README.md#mlu590-images) downloads the [pinned weights](../../../models/videocof/config.json) from Hugging Face. The edit contains 33 frames at 10 fps and is saved as `outputs/edited/gen_source.mp4`.

```bash
tianyi/platforms/MLU_590/videocof/run.sh --video /outputs/source.mp4 \
  --prompt 'Make the cup blue.' --seed 42 --output-dir /outputs/edited
```

## Evaluation

```bash
python3 evaluation/videocof/evaluate_MLU590.py --model videocof
```

The runner downloads the first 25 sorted IDs in each of the four [VideoCoF-Bench](https://huggingface.co/datasets/XiangpengYang/VideoCoF-Bench) tasks. It processes the four A100 groups in sequence with seeds 42–141. The author's evaluator reports CLIP-T, CLIP-F, Q-edit and DINO temporal consistency in `outputs/videocof/bench-mlu590/metrics.json`.
