# Merlin on VerSe19

The [VerSe 2019](https://github.com/anjany/verse) test set provides CTs and reference vertebral segmentations. This evaluation includes all 34 test CTs with matching [Genant reference grades](https://osf.io/4skx2/) and at least one observed thoracolumbar grade. The 319 scored vertebrae include 50 with grade above zero.

The evaluator crops around each vertebra's reference-mask centroid, compares mean cosine similarities to four positive and four negative prompts, and computes binary F1. The archived single-A100 run scored **0.30** (48 TP, 222 FP, 2 FN, 47 TN). This F1 measures fracture classification given reference-mask localization.

```bash
scripts/run_a100.sh a100-cu124-merlin python -m evaluation.verse19_merlin.evaluate \
    --work-dir outputs/merlin-verse19
```

The evaluator downloads the public test archive and reference table. To score completed predictions separately:

```bash
python3 -m evaluation.verse19_merlin.score outputs/merlin-verse19/predictions.json
```
