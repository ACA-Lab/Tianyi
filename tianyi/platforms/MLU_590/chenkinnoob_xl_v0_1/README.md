# ChenkinNoob XL v0.1 on MLU590

ChenkinNoob XL v0.1 is an SDXL text-to-image model. The shared MLU590 image downloads the pinned Diffusers components from Hugging Face. Both platforms use FP16, a CPU generator and 50 Euler steps with guidance 7.5 at 512 × 512. The model's VAE decodes in FP32 through the original upcast path. [Checkpoint and settings](../../../models/chenkinnoob_xl_v0_1/config.json)

```sh
bash tianyi/platforms/MLU_590/chenkinnoob_xl_v0_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chenkinnoob_xl_v0_1/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.15625** and A100 scored **0.16250**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chenkinnoob_xl_v0_1
```
