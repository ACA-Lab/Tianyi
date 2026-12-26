# FLUX.2 Klein 9B KV FP8 on MetaX C500

The [FP8 model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-kv-fp8/tree/8430c03ee457ea86907ed31a009cd56280df003d) edits an image using a text instruction
and a cached reference. The workflow loads the [Qwen 3 encoder](https://huggingface.co/Comfy-Org/flux2-klein-9b/tree/1138ce884c8e977cdacacbe779784fec4426bb3f)
and [FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/tree/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965). It scales the original image to
one megapixel with Lanczos and passes the same reference to both conditioning branches.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your assigned render node. For gated downloads, export `HF_TOKEN` with access to the FP8 model.

Example input · [castle.jpg](../../../models/flux2_klein_kv_9b_fp8_edit/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/flux2_klein_kv_9b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_kv_9b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

The sampler uses four Euler steps, the FLUX.2 schedule, CFG 1 and CPU noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits with seeds
42–91. The normalized score was **0.718** on C500 and **0.748** on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model flux2_klein_kv_9b_fp8_edit
```
