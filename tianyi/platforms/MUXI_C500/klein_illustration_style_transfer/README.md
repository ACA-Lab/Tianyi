# FLUX.2 Klein Illustration Style Transfer on MetaX C500

This editor applies the style of a second image to a content image while preserving its composition. Both platforms use the BF16 Klein 4B checkpoint, the `cifk4002` adapter, 16 steps, and a CPU-seeded generator. Both pass guidance 4.0 to the distilled sampler. The content image determines the output size, with the long side scaled to 768 and both dimensions rounded to multiples of 64. C500 maps the published Kohya adapter names to the Diffusers loader and preserves the original weights and alpha. [Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) · [Adapter](https://huggingface.co/nappa114514/Flux_Klein_illustration_style_transfer/tree/bbc56a6dcaf298ff316263939aad5b60d44a2ae3)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the checkpoint and adapter.

Example inputs · [castle.jpg](../../../models/klein_illustration_style_transfer/castle.jpg) · [flux-clay.jpg](../../../models/klein_illustration_style_transfer/flux-clay.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_illustration_style_transfer/run.sh \
  --image /workspace/tianyi/models/klein_illustration_style_transfer/castle.jpg \
          /workspace/tianyi/models/klein_illustration_style_transfer/flux-clay.jpg \
  --prompt 'Transfer the style of image2 to image1.' \
  --seed 42 --output /outputs/stylized.png
```

The OmniConsistency evaluator uses 100 pairs and reports DINOv2 similarity to the paired target and original content. [Evaluation](../../../../evaluation/omni_consistency/README.md)

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.37:/opt/tianyi/transformers-4.57 \
  bash scripts/run_muxic500.sh -m evaluation.omni_consistency.evaluate_MUXIC500 \
  --output-dir /outputs/omni_consistency
```
