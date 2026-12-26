# Step1X-Edit i1258

Step1X-Edit i1258 follows a text instruction to edit an RGB image. The native
v1.0 pipeline uses Qwen2.5-VL-7B for conditioning and keeps the reference
image's aspect ratio. The MLU590 entry uses the same unquantized BF16 DiT,
FlashAttention, and 28-step CFG 6 sampling as the A100 entry. The MLU port
splits RMSNorm launches to fit the device grid limit.

The launcher downloads the pinned [i1258 weights and VAE](https://huggingface.co/stepfun-ai/Step1X-Edit/tree/752c0bc28a43f56249f588432a5964f1878c01ff)
and [Qwen2.5-VL-7B encoder](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)
to the shared Hugging Face cache.

Example input · [castle.jpg](../../../models/step1x_edit_i1258/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/step1x_edit_i1258/run.sh \
  --image /workspace/tianyi/models/step1x_edit_i1258/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads the
benchmark, generates the fixed 50 edits, and reports the Judge mean.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model step1x_edit_i1258
```
