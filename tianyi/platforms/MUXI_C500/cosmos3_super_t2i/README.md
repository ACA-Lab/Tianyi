# Cosmos3 Super Text2Image on MetaX C500

[NVIDIA Cosmos3 Super](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image)
generates a 1024 × 1024 image from a caption. The runner uses the
[A100 pipeline](../../../models/cosmos3_super_t2i/infer.py) with BF16 weights,
CPU offload, 50 UniPC steps, flow shift 3 and guidance 4. Both the prompt
and the output go through the native safety checks.

## Inference

Use the [shared image](../whitebox_cartoonizer/README.md#inference), set
`MUXI_RENDER_DEVICE` and place the [A100 rounding table](../pyramid_flow_sd3/README.md#inference)
at `outputs/a100-trig.npz` for seeded noise. Export `HF_TOKEN` with access
to the model and [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail).
The runner downloads both and [Qwen3Guard](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)
from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/cosmos3_super_t2i/run.sh \
  --prompt 'A ceramic vase on a wooden table' --seed 42 --output /outputs/vase.png
```

## Evaluation

The [paired GenEval run](../../../../evaluation/cosmos3_geneval/README.md#metax-c500)
covers 99 of the first 100 prompts. It omits zero-based position 73 and
keeps the original seeds for all subsequent prompts.

```sh
python3 -m evaluation.cosmos3_geneval.evaluate_MUXIC500
```
