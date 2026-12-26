# FLUX-Text on MLU590

[FLUX-Text](https://huggingface.co/GD-ML/FLUX-Text) replaces text inside a masked region of a document. The multisize adapter takes three images in order. Supply the new text rendered in black on white, a mask with the editable region in white, and the original document.

## Inference

Accept the [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) license and set `HF_TOKEN`. Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [author code](https://github.com/AMAP-ML/FluxText/tree/d406544eed05a4a705693ff8e50b02382879fc79) and uses the same [weights and sampling settings](../../../models/flux_text/config.json) as A100.

The model selects the resolution from the source dimensions and runs 28 BF16 steps with guidance 3.5.

Example inputs · [report-glyph.png](../../../models/flux_text/report-glyph.png) · [report-mask.png](../../../models/flux_text/report-mask.png) · [report-canvas.png](../../../models/flux_text/report-canvas.png)

```sh
bash tianyi/platforms/MLU_590/flux_text/run.sh \
  --image /workspace/tianyi/models/flux_text/report-glyph.png \
          /workspace/tianyi/models/flux_text/report-mask.png \
          /workspace/tianyi/models/flux_text/report-canvas.png \
  --prompt 'A document with the title "Annual report"' \
  --output outputs/filled.png
```

## Evaluation

The [VDEBench word-fill evaluator](../../../../evaluation/vde_wordfill/README.md) prepares 50 document edits and renders each target glyph. Run all 50 edits in order. The VAE stream starts at seed 42
and advances twice per edit. Each fill latent has a separate seed from 42 to 91.
ImgEdit Judge compares the three inputs and the edited page against the original
instruction and scores three criteria on a scale of 1 to 5.

```sh
python3 evaluation/vde_wordfill/evaluate_MLU590.py --model flux_text
```
