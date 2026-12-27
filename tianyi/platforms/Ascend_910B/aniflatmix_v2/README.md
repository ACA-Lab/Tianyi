# AniFlatMix v2 on Ascend 910B

The runner loads [AniFlatMix v2](https://huggingface.co/OedoSoldier/aniflatmix) with the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [CLIP weights](https://huggingface.co/unsloth/FLUX.1-schnell).

```bash
bash tianyi/platforms/Ascend_910B/aniflatmix_v2/run.sh --prompt 'A white cat sitting on a red tiled roof' --seed 42 --output /outputs/aniflatmix_v2.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model aniflatmix_v2
```
