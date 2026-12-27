# FLUX Krea BLAZE on Ascend 910B

The [BLAZE workflow](https://huggingface.co/MintLab/FLUX-Krea-BLAZE) runs four UniPC steps at 960 × 544, doubles the image size and runs four more steps. The runner downloads the [text encoders](https://modelscope.cn/models/comfyanonymous/flux_text_encoders) and [VAE](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev) from ModelScope.

```bash
bash tianyi/platforms/Ascend_910B/flux_krea_blaze/run.sh --prompt 'A Swiss alpine valley at sunrise' --seed 42 --output /outputs/valley.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_krea_blaze
```
