# Shap-E on MetaX C500

Shap-E generates an implicit 3D object from text and renders 20 turntable views.
Both platforms use the same FP16 checkpoint, 64 Heun steps, guidance 15
and a seeded accelerator generator. Each view is rendered at 64 × 64.
[Model weights](https://huggingface.co/openai/shap-e/tree/7bd337afdea1c17842e1c3cc45c4e268356dba40)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/shap_e/run.sh \
  --prompt 'A wooden chair with a straight backrest' --seed 1457 --output /outputs/chair
```

The evaluation scores 25 prompts and 500 native views with CLIP ViT-L/14.
The same scorer gave **20.2305** for C500 outputs and **20.3543** for A100 outputs.
[GPT-Eval3D evaluation](../../../../evaluation/gpteval3d/README.md)

```sh
python3 -m evaluation.gpteval3d.evaluate_MUXIC500 --model shap_e
```
