# Qwen Edit 2511 Studio DeLight

Each RGB fixture is resized to 512 × 512 before inference. Inference prepends `Neutral uniform lighting Preserve identity and composition` and a space to the instruction. The judge reads the original instruction. Outputs are requested at 512 × 512. The adapter weight is 1. Sampling uses 16 steps and true CFG 4.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_studio_delight/run.sh \
  --image /workspace/tianyi/models/qwen_edit_studio_delight/portrait.jpg \
  --prompt 'Keep the natural skin texture and soften the shadows.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_studio_delight
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/QIE-2511-Studio-DeLight/tree/a5c2440989ba6a025ac99acac095369486e32774)

Archived run `M001578-edit-20` generated and scored all 50 images. Its ImgEdit Judge mean was **3.42/5 (0.684)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
