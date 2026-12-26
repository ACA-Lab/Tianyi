# Lametta on MetaX C500

[Lametta](https://huggingface.co/Lasorco/lametta) generates 512 × 512 illustrations from text. It uses the [A100 settings](../../../models/lametta/config.json) with 50 DDIM steps, guidance 7.5 and a seeded CPU generator.

## Inference

[Build the shared image and select a C500](../README.md#setup). The runner downloads the v2012 FP16 checkpoint from Hugging Face and the [Stable Diffusion 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) from ModelScope. Sampling runs on C500. The runner releases the card before decoding on CPU to keep the VAE in FP16.

```sh
bash tianyi/platforms/MUXI_C500/lametta/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/lametta.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141 and averages the two category scores. CPU decoding takes several hours for this batch.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lametta
```
