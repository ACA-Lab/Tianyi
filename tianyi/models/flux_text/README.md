# FLUX-Text

The word-fill model edits text in a document using a white glyph canvas with
black text, an editable-region mask, and a source image. The archived run used
one A100, FLUX.1 Fill dev in BF16, the multisize adapter, and 28 denoising steps.
The launcher shares the CUDA 12.4 image and uses the author's low-memory path.
Downloading the FLUX.1 Fill dev base requires Hugging Face access to that model.

Example inputs · [report-glyph.png](report-glyph.png) · [report-mask.png](report-mask.png) · [report-canvas.png](report-canvas.png)

```bash
bash tianyi/models/flux_text/run.sh \
    --image /workspace/tianyi/models/flux_text/report-glyph.png /workspace/tianyi/models/flux_text/report-mask.png /workspace/tianyi/models/flux_text/report-canvas.png \
    --prompt 'A document with the title "Annual report"' --output outputs/filled.png
python3 -m evaluation.vde_wordfill.evaluate --model flux_text
```

The archived 50-case score was **3.65 / 5 = 0.73**. The current public FLUX-Text
revision supplies the same adapter and YAML as the archived revision.

[Author code](https://github.com/AMAP-ML/FluxText/tree/d406544eed05a4a705693ff8e50b02382879fc79) · [Adapter](https://huggingface.co/GD-ML/FLUX-Text/tree/dcebeaee2f9fdb2876706a9b803b9413408f1f4f) · [Evaluation](../../../evaluation/vde_wordfill/README.md)
