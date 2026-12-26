# VDEBench word-fill evaluation

The archived set contains 50 VDEBench document edits with one allowed text
region per document. The evaluator downloads the source and mask bytes from the
fixed VDEBench release and renders the target glyph with the author renderer
and the font used in the archived run. It uses the frozen BLIP-2 caption and
target text for inference and the original editing instruction for judging.

```bash
python3 -m evaluation.vde_wordfill.evaluate --model flux_text
```

The ImgEdit Judge scores compliance, visual naturalness, and physical and detail
integrity. Source citations and licenses for the reconstructed documents are
listed per case.

[VDEBench release](https://huggingface.co/datasets/hongzhuyi/VDEBench/tree/e8ad086aeee79b18b2cec99d88231b5cbbb2b231) · [AnyText font source](https://huggingface.co/spaces/modelscope/AnyText/tree/9ec377d93f0b8ee69daa3b8b364c22d5f5467a9/font) · [Case manifest](cases.json)

## MetaX C500

[FLUX-Text](../../tianyi/platforms/MUXI_C500/flux_text/README.md) uses the same
50 glyph, mask, and source triplets. The ImgEdit Judge sees the three inputs
and the edited document in that order. Run all stages from the repository root.

```bash
python3 -m evaluation.vde_wordfill.evaluate_MUXIC500 --model flux_text
```

Use `--phase prepare`, `--phase generate`, or `--phase score` to run one stage.
The per-edit responses and final metrics are in `outputs/flux_text/vde_wordfill50_muxic500/`.
