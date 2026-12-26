# Wuli Qwen-Image-2512 Turbo 4-step on MetaX C500

Wuli Turbo is a LoRA for generating images with Qwen-Image-2512 in four
denoising steps. The [A100 configuration](../../../models/wuli_qwen_image_2512_turbo_4step/config.json)
loads the BF16 V3.0 adapter at scale 1 and uses the base FlowMatch Euler
scheduler. Both platforms use sequential CPU offload, 1328 × 1328 images
and true CFG 1.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. The shared C500 image
downloads the [base model](https://modelscope.cn/models/Qwen/Qwen-Image-2512)
from ModelScope and the [adapter](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA/tree/5f56f05d8c57093e1f2d27826bc9a6c8b16869f7)
from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/wuli_qwen_image_2512_turbo_4step/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/wuli_qwen_image_2512_turbo_4step/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. C500 matched A100 on all 80 single-object and 20
two-object prompts, with a category mean of 1.0.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuli_qwen_image_2512_turbo_4step
```
