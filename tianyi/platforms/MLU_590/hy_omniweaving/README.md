# HY-OmniWeaving on MLU590

[Tencent's OmniWeaving](https://github.com/Tencent-Hunyuan/OmniWeaving/tree/8a741ab251939eff1f0ee25f3de59fbf7b8ac3fe)
uses a reference image and a prompt to generate a video. The shared
inference code downloads the [model](https://huggingface.co/tencent/HY-OmniWeaving/tree/ddb4e6debe169398701dcc39b175f6a3c1a7538e)
and its encoders from Hugging Face and ModelScope. The
[configuration](../../../models/hy_omniweaving/config.json) pins each revision.

## Inference

A single MLU590 denoises
in BF16 for 50 steps with guidance 6. As in the A100 run, the transformer
loads four blocks at a time from host memory. The VAE decodes 81 frames
at 16 fps. A square input produces a 640 × 640 video.

Example input · [bench.jpg](../../../models/hy_omniweaving/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/hy_omniweaving/run.sh \
  --image /workspace/tianyi/models/hy_omniweaving/bench.jpg --seed 42 \
  --prompt 'The camera slowly moves toward the subject.' \
  --output /outputs/omniweaving.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hy_omniweaving
```

The evaluator downloads [15 VBench-I2V pairs](../../../../evaluation/vbench_i2v/fixtures.json)
and generates one clip per pair with seeds 42–56. It scores background
consistency and aesthetic quality on MLU and the other eight dimensions
on CPU. The ten-dimension mean is in
`outputs/hy_omniweaving/vbench-i2v15-mlu590/vbench_metrics.json`.
