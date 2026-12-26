# ContentV-8B on MetaX C500

[ContentV-8B](https://huggingface.co/ByteDance/ContentV-8B) generates video
from a text prompt. The C500 runner uses ByteDance's transformer, model CPU
offload and the [A100 configuration](../../../models/contentv_8b/config.json).
The text encoders and transformer run in BF16 and the Wan VAE decodes in FP32.

## Inference

The shared C500 image includes the [ContentV pipeline](https://github.com/bytedance/ContentV).
Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The first run
downloads the checkpoint from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/contentv_8b/run.sh \
    --prompt "A red kite glides above a beach" --seed 42 --output /outputs/kite.mp4
```

The A100 and C500 benchmarks generate 49 frames at 768 × 432 and 24 fps.
The author's full example uses 125 frames. Both benchmarks use 50 sampling
steps and the pipeline's default guidance scale of 6.

## Evaluation

Run [VBench T2V](../../../../evaluation/vbench_t2v/README.md) on the same
15 prompts and seeds as A100. The CPU scorer averages 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model contentv_8b
```
