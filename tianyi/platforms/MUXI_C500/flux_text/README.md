# FLUX-Text on MetaX C500

FLUX-Text replaces text in a document using [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and the [multisize adapter](https://huggingface.co/GD-ML/FLUX-Text).
The low-memory pipeline runs in BF16 with 28 steps and guidance 3.5.
It chooses the output size from the source dimensions.

## Inference

Follow the [C500 setup](../README.md#setup) with a Hugging Face token that has
access to FLUX.1 Fill dev. Save the shared [A100 lookup table](../pyramid_flow_sd3/README.md#inference) in the repository's `outputs` directory. Supply the target glyph in black on white,
the editable-region mask, and the source document in that order.

Example inputs · [report-glyph.png](../../../models/flux_text/report-glyph.png) · [report-mask.png](../../../models/flux_text/report-mask.png) · [report-canvas.png](../../../models/flux_text/report-canvas.png)

```bash
bash tianyi/platforms/MUXI_C500/flux_text/run.sh \
  --image /workspace/tianyi/models/flux_text/report-glyph.png \
          /workspace/tianyi/models/flux_text/report-mask.png \
          /workspace/tianyi/models/flux_text/report-canvas.png \
  --prompt 'A document with the title "Annual report"' \
  --output /outputs/filled.png
```

## Evaluation

Run the [50 VDEBench word-fill edits](../../../../evaluation/vde_wordfill/README.md)
in order. Both VAE samples share one random stream seeded at 42 for the run.
Fill latents use seeds 42–91. The ImgEdit Judge scores the edited documents.

```bash
python3 -m evaluation.vde_wordfill.evaluate_MUXIC500 --model flux_text
```
