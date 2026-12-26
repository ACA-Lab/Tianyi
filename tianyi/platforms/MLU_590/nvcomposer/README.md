# NVComposer on MLU590

[NVComposer](https://huggingface.co/TencentARC/NVComposer) takes two photographs of a scene and generates 14 new views along a spherical camera path. It runs eight DDIM steps in FP16 at 576 × 320 and writes a 6 fps MP4.

## Inference

The first run downloads the checkpoint from Hugging Face.

Example inputs · [view_a.jpg](../../../models/nvcomposer/view_a.jpg) · [view_b.jpg](../../../models/nvcomposer/view_b.jpg)

```sh
bash tianyi/platforms/MLU_590/nvcomposer/run.sh \
  --images /workspace/tianyi/models/nvcomposer/view_a.jpg \
           /workspace/tianyi/models/nvcomposer/view_b.jpg \
  --output /outputs/nvcomposer.mp4
```

## Evaluation

```sh
python3 evaluation/nvcomposer_re10k/evaluate_MLU590.py --model nvcomposer
```

The evaluation downloads one [RealEstate10K](https://huggingface.co/datasets/yiren-lu/re10k_pixelsplat) test shard. It uses frames 52 and 101 as inputs and compares the generated views with frames 69, 84 and 95 using Inception-v3 on CPU. Single-scene KID was 0.112298 on MLU590 and 0.110853 on A100. This measures image appearance across unpaired views.

The video and `metrics.json` are in `outputs/nvcomposer/re10k-mlu590/`. Add `--score-only` to reuse the video.
