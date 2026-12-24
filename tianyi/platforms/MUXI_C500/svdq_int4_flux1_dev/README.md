# SVDQuant INT4 FLUX.1-dev on MetaX C500

[SVDQuant](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev/tree/0c824f154235c9fbddff83e8c495d833217cd76c)
compresses the FLUX.1-dev transformer with 4-bit weights and low-rank
projections. C500 uses the [A100 pipeline](../../../models/svdq_int4_flux1_dev/infer.py)
with MetaX kernels for the quantized layers.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card. The runner downloads the
two-file INT4 checkpoint from Hugging Face and the remaining
[FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/svdq_int4_flux1_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with CPU seeds 42–141. The [configuration](config.json) uses 1024 × 1024 images, 50 steps,
guidance 3.5 and a 512-token limit. The text encoders and VAE run in BF16.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svdq_int4_flux1_dev
```
