# JujoHotaru Comic 1 eye LoRA

[Comic 1 Type 1](https://huggingface.co/JujoHotaru/lora/blob/43dc6309b7d79357b80f72c37a38f7be6d557415/comiceye/README.md)
adds a squeezed-shut manga eye expression to Stable Diffusion 1.5.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The loader downloads [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/jujohotaru_comic_eye/run.sh \
  --prompt 'anime portrait with comic >_< eyes' --seed 42 \
  --output /outputs/jujohotaru_comic_eye/portrait.png
```

The [A100 loader](../../../models/jujohotaru_comic_eye/infer.py) keeps
the adapter unfused at weight 1.0. Both platforms denoise in FP16 and
decode in FP32. Each image uses 512 × 512 pixels, 50 PNDM steps,
guidance 7.5 and an empty negative prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 original
prompts with CPU seeds 42–594. It measures prompt alignment across six
categories. It has no separate score for eye expressions.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jujohotaru_comic_eye --full
```

Images and scores go to `outputs/jujohotaru_comic_eye/geneval553_muxic500/`.
Add `--score-only` to score existing images.
