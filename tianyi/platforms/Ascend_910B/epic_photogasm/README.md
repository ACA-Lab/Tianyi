# epiCPhotoGasm on Ascend 910B

The first run downloads [epiCPhotoGasm](https://huggingface.co/Yntec/epiCPhotoGasm/tree/1bf292cfcf95e0f055838a71645b2c687c3fd597). The [A100 settings](../../../models/epic_photogasm/config.json) use 50 DDIM steps at 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/epic_photogasm/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model epic_photogasm
```
