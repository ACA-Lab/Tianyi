# Sulphur 2 Base on MetaX C500

[Sulphur 2 Base](https://huggingface.co/SulphurAI/Sulphur-2-base) generates
a video and its soundtrack from text. The [A100 workflow](../../../models/sulphur_2_base/workflow.json)
runs eight Euler ancestral CFG++ steps, doubles the latent resolution, then
refines the result with three LCM steps. The first stage uses the requested
seed and the second uses 42.

## Inference

[Build the C500 image](../README.md#setup) and select a card.
The first run downloads the [checkpoint, LoRA, upscaler and text encoder](../../../models/sulphur_2_base/config.json)
from Hugging Face. The output contains 241 frames at 1344 × 768 and 24 fps.

```sh
bash tianyi/platforms/MUXI_C500/sulphur_2_base/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) evaluates 15 prompts
with seeds 42–56 and averages 16 visual dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sulphur_2_base
```
