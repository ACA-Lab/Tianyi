# Juggernaut XI v11 on MLU590

Juggernaut XI v11 is an SDXL text-to-image model. The MLU590 entry loads the published Diffusers components in FP16 and keeps the pipeline's native VAE upcast for decoding. The GenEval settings match A100 at 512 × 512, 50 Euler steps, guidance 7.5 and CPU seeds. [Checkpoint](https://huggingface.co/RunDiffusion/Juggernaut-XI-v11/tree/f836518c7a75f47a9e26bc661ff9509ef2ceb7c0)

## Inference

```sh
tianyi/platforms/MLU_590/juggernaut_xi_v11/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xi_v11
```
