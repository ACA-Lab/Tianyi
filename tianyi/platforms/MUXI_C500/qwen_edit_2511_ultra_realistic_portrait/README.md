# Qwen Image Edit 2511 Ultra-Realistic Portrait on MetaX C500

Ultra-Realistic Portrait is a LoRA for applying photorealistic portrait edits to an input image. C500 uses the A100 inference entry point with the same BF16 weights, 512 × 512 images, 16 steps and true CFG 4. Inference adds the same `ultra-realistic portrait` prefix to the prompt. The first run downloads the pinned [base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) and [portrait adapter](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Ultra-Realistic-Portrait/tree/78ae4115a70bd234799747675f096be3c58f0c87).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE`.

Example input · [portrait.jpg](../../../models/qwen_edit_2511_ultra_realistic_portrait/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_ultra_realistic_portrait/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_ultra_realistic_portrait/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_ultra_realistic_portrait
```

[ImgEdit50](../../../../evaluation/imgedit/README.md) scores edits against the original instructions with the same Judge settings as A100. The accepted C500 run scored **0.686**.
