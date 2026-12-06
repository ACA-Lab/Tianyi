# ReStyle YouTube-VOS and WikiArt evaluation

```bash
GPU_ID=0 python -m evaluation.ltx23_restyle.evaluate
```

The evaluator recreates 100 four-second clips from the public [YouTube-VOS 2019 validation set](https://youtube-vos.org/dataset/vos/) and pairs them with the frozen [WikiArt references](https://huggingface.co/datasets/huggan/wikiart/tree/d559852d2b232e0fcf195e775866964f0564f2b5). The references cover ten styles. Clips use 97 frames at 576 × 320 and 24 fps. The archived run distributed requests across seven A100 cards. The command uses one card.

The archived VBench custom-input scores were 0.95286 for subject consistency, 0.94892 for background consistency, and 0.97807 for motion smoothness. Paired DINO and CLIP source-content cosines were 0.14790 and 0.54630, and the CLIP style-reference cosine was 0.50915. These exploratory metrics cover content, motion, and resemblance to the style reference. Training overlap is unknown.

Add `--score-only` to score existing clips and write `metrics.json` and the per-clip scores.
