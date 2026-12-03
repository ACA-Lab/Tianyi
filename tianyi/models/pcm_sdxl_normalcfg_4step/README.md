# PCM SDXL Normal CFG 4-Step

Load the normal-CFG four-step PCM adapter at scale 1 on the original FP16 SDXL base. The archived run used a DDIM scheduler with trailing timestep spacing, clip_sample disabled and set_alpha_to_one disabled. The archived run used 512 × 512 images, 4 steps, guidance 3 and a CUDA generator. [Adapter](https://huggingface.co/wangfuyun/PCM_Weights/tree/39560fead4ce00f94db3cb8e93dd8fba90ec0be6) · [Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Configuration](config.json)

```sh
bash tianyi/models/pcm_sdxl_normalcfg_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pcm_sdxl_normalcfg_4step/bench.png
```

GenEval accepted 21/80 single-object images and 0/20 two-object images. Mean category accuracy was **0.13125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model pcm_sdxl_normalcfg_4step
```
