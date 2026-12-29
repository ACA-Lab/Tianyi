# PCM SDXL Normal CFG 4-Step on Ascend 910B

The [PCM adapter](https://huggingface.co/wangfuyun/PCM_Weights/tree/39560fead4ce00f94db3cb8e93dd8fba90ec0be6) runs at scale 1 on [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). It takes four DDIM steps at 512 × 512 with guidance 3.

```bash
bash tianyi/platforms/Ascend_910B/pcm_sdxl_normalcfg_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.125**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model pcm_sdxl_normalcfg_4step
```
