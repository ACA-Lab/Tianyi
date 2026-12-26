# Wuli Qwen-Image-2512 Turbo 2-step on MetaX C500

Wuli Turbo V1.0 is a LoRA that generates an image with Qwen-Image-2512 in two
denoising steps. C500 uses the [A100 runner](../../../models/wuli_qwen_image_2512_turbo_2step/infer.py)
with BF16 weights, adapter scale 1, sequential CPU offload and the base
FlowMatch Euler scheduler.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. On first use, the shared
C500 image downloads [Qwen-Image-2512](https://modelscope.cn/models/Qwen/Qwen-Image-2512)
from ModelScope and the [2-step LoRA](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA-2-Steps/tree/85afdc701a730b8866d9aa7c7a2eb5bf019b8c00)
from Hugging Face. The runner generates a 1328 × 1328 image with true CFG 1.

```sh
bash tianyi/platforms/MUXI_C500/wuli_qwen_image_2512_turbo_2step/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/wuli_qwen_image_2512_turbo_2step/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. Both platforms passed 79 of 80 single-object prompts.
C500 passed 17 of 20 two-object prompts and A100 passed 16. The mean of the
two category scores was 0.91875 on C500 and 0.89375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuli_qwen_image_2512_turbo_2step
```
