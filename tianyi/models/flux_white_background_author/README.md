# White Background on A100

[White Background](https://huggingface.co/gokaygokay/Flux-White-Background-LoRA/tree/15bd85440adb3ef39c6432717646b1d71f1e0d94)
places the subject at the center of a plain white background. This [preset](config.json)
appends `, in the middle, white background` to the prompt, following the author’s examples.

## Inference

Build the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. Both platforms use FP16,
28 FlowMatch Euler steps and guidance 3.5 at 1024 × 1024. The VAE decodes in FP32.

```sh
bash tianyi/models/flux_white_background_author/run.sh \
    --prompt 'a blue teacup' --seed 42 --output /outputs/flux_white_background.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.
The evaluator scores the original object labels after the launcher adds the background instruction.

```sh
python3 evaluation/geneval/evaluate.py --model flux_white_background_author
```
