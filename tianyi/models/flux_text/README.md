# FLUX-Text

[FLUX-Text](https://huggingface.co/GD-ML/FLUX-Text) replaces text in a document.
It takes a glyph image, a region mask and the original page, in that order.
The multisize adapter selects a resolution from the page dimensions.

## Inference

Accept the [FLUX.1 Fill dev license](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
and set `HF_TOKEN`. The launcher uses the [author's low-memory pipeline](https://github.com/AMAP-ML/FluxText/tree/d406544eed05a4a705693ff8e50b02382879fc79)
in BF16 with 28 steps and guidance 3.5.

Example inputs · [report-glyph.png](report-glyph.png) · [report-mask.png](report-mask.png) · [report-canvas.png](report-canvas.png)

```bash
bash tianyi/models/flux_text/run.sh \
    --image /workspace/tianyi/models/flux_text/report-glyph.png /workspace/tianyi/models/flux_text/report-mask.png /workspace/tianyi/models/flux_text/report-canvas.png \
    --prompt 'A document with the title "Annual report"' --seed 42 --output /outputs/filled.png
```

## Evaluation

[VDEBench](../../../evaluation/vde_wordfill/README.md) runs 50 edits in order.
The VAE stream starts at seed 42 and advances twice per edit. Fill latents use
separate seeds from 42 to 91. ImgEdit Judge scores each edit on three criteria.
The final score is the mean rating divided by five.

```bash
python3 evaluation/vde_wordfill/evaluate.py --model flux_text
```
