# OOO Anima

Run [OOO Anima v10](https://huggingface.co/oron1208/OOO_Anima) on one 910B. The runner downloads the checkpoint and [Anima text encoder and VAE](https://huggingface.co/circlestone-labs/Anima) from Hugging Face. See the model cards for license terms.

```bash
bash tianyi/platforms/Ascend_910B/ooo_anima/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) uses 100 prompts, 1024 × 1024 images, 40 Euler ancestral steps and CFG 4.5.

```bash
python -m evaluation.geneval.evaluate_ascend910b --model ooo_anima
```
