# Krea 2 Turbo Style Reference on MLU590

Krea 2 Turbo generates an image from a text prompt and a reference image that
supplies the painting or rendering style. The launcher uses the author's
Ostris pipeline and Style Reference LoRA. The preset uses 512 × 512, eight
denoising steps, guidance 0, and BF16 with model CPU offload.
[Base](https://modelscope.cn/models/krea/Krea-2-Turbo/files) · [Adapter](https://huggingface.co/ostris/krea2_turbo_style_reference/tree/269e1e4266b89bbabdc64a4f8cebfa0b7254078a)

Example input · [flux-clay.jpg](../../../models/krea2_style_reference/flux-clay.jpg)

```sh
bash tianyi/platforms/MLU_590/krea2_style_reference/run.sh \
  --image /workspace/tianyi/models/krea2_style_reference/flux-clay.jpg \
  --prompt 'a white yeti reading a book' \
  --output /outputs/yeti.png
```

GenEval measures prompt adherence on the first 100 prompts with the author's
fixed style image. The evaluator downloads the reference and uses the same
prompt suffix and seeds as A100.
[Reference image](https://huggingface.co/ostris/Krea2OstrisEdit/blob/f7c8fb245171282be356f9fb00e9710dc1830042/images/style_ref_clean.png)

```sh
python3 evaluation/krea2_style/evaluate_MLU590.py --model krea2_style_reference
```
