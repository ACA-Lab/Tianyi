# NoobAI XL V-Pred 1.0 on MetaX C500

NoobAI XL V-Pred is an SDXL model for generating illustrations from text.
The runner downloads the [published components](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/tree/66aa55e3469c27c29a89813cd35dd95fb7485fa1)
from Hugging Face. It loads the model in FP16 and decodes images in FP32.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the
repository root.

```bash
bash tianyi/platforms/MUXI_C500/noobai_xl_vpred_1_0/run.sh \
  --prompt 'an illustration of a stone bridge over a forest stream' --seed 42 \
  --output /outputs/noobai_xl_vpred_1_0/bridge.png
```

The [author's Diffusers example](https://huggingface.co/Laxhar/noobai-XL-Vpred-1.0/blob/66aa55e3469c27c29a89813cd35dd95fb7485fa1/README.md#method-iv-diffusers)
uses Euler with v-prediction and zero terminal SNR. The [configuration](config.json)
sets the same negative prompt, 28 steps, guidance 5 and an 832 × 1216 canvas.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image
per prompt with CPU seeds 42–594 and averages the six category accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model noobai_xl_vpred_1_0 --full
```

Results are saved in `outputs/noobai_xl_vpred_1_0/geneval553_muxic500/`.
Add `--score-only` to score the same 553 images again.
