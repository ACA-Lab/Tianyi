# Mann-E Dreams on MLU590

Mann-E Dreams is an SDXL text-to-image model. The MLU590 entry loads the published Diffusers components in FP16 and keeps the pipeline's native VAE upcast for decoding. The GenEval settings match A100 at 512 × 512, 50 Euler steps, guidance 7.5 and CPU seeds. [Checkpoint](https://huggingface.co/mann-e/Mann-E_Dreams/tree/aeab11b103b9211559139b4039011f634722a758)

## Inference

```sh
tianyi/platforms/MLU_590/mann_e_dreams/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mann_e_dreams
```
