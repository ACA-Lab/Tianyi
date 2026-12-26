# QuantStack FLUX.2 Klein 9B KV GGUF on MetaX C500

FLUX.2 Klein 9B edits a reference image from a text instruction. The shared
A100 workflow uses QuantStack's Q6_K checkpoint and its CPU KV cache node.
It uses Lanczos reference resizing, 1024 × 1024 output, four Euler steps,
CFG 1 and CPU-seeded noise.
[Model weights](https://huggingface.co/QuantStack/FLUX.2-Klein-9B-KV-GGUF/tree/f4b7b4b0750b7b5cd112f9cc6e386a2ded10061f) ·
[Text encoder and VAE](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [castle.jpg](../../../models/quantstack_klein_9b_kv_gguf/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/quantstack_klein_9b_kv_gguf/run.sh \
  --image /workspace/tianyi/models/quantstack_klein_9b_kv_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/claymation.png
```

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates the same
50 reference images, instructions and seeds as A100. The paired ImgEdit
Judge gave C500 3.69/5 and A100 3.78/5.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model quantstack_klein_9b_kv_gguf
```
