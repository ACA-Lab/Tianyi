# AniFlatMix v2 on MLU590

[AniFlatMix v2](https://huggingface.co/OedoSoldier/aniflatmix/tree/5ed6e29c8b9c4fe5a22fba4589ba11209b304a0d) is a Stable Diffusion 1.5 checkpoint for flat-color anime illustrations. The launcher downloads the checkpoint and the pinned CLIP files used by A100. Both launchers use the checkpoint's VAE, FP16, 512 × 512 output, 20 PNDM steps and guidance 7.5. Each device seeds its own noise generator.

## Inference

```sh
bash tianyi/platforms/MLU_590/aniflatmix_v2/run.sh --prompt 'an anime illustration of a bench under cherry blossoms' --seed 42 --output /outputs/aniflatmix_v2/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model aniflatmix_v2
```

The archived GenEval scores over 100 prompts were 0.55000 on MLU590 and 0.52500 on A100.
