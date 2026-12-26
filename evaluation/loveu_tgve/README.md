# LOVEU-TGVE video editing

[TemporalNetXL on MetaX C500](../../tianyi/platforms/MUXI_C500/temporalnet_xl/README.md) uses 15 clips from [LOVEU-TGVE](https://github.com/showlab/loveu-tgve-2023). The evaluator downloads the archive and selects the videos, prompts and seeds in [fixtures.json](fixtures.json). It edits the first 17 frames of each clip at the original frame rate, with a separate CPU generator per clip and seeds 42–56.

```sh
python3 -m evaluation.loveu_tgve.evaluate_MUXIC500 --model temporalnet_xl
```

[CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) compares eight evenly spaced frames with the official target caption. The score averages the frame cosines within each clip and then averages the 15 clip scores. Adjacent-frame similarity is reported separately.

The default output directory is `outputs/temporalnet_xl/loveu-tgve15-muxic500/`. It contains the edited videos, `per_case.jsonl` and `summary.json`.
