# Ponpoke FLUX.2-klein-9B on MLU590

This text-to-image model uses the distilled [FLUX.2-klein-9B base](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B) and replaces its text encoder and tokenizer with [Ponpoke's Qwen3 variant](https://huggingface.co/ponpoke/flux2-klein-9b-uncensored-text-encoder/tree/fba36e796aac081246708dd30392a401ba44922e). It uses BF16, a 1024 × 1024 canvas, four steps and guidance 1.0. Sequential offload keeps inactive weights in host memory and moves weights to the MLU as each layer runs.

## Inference

Accept the encoder repository terms on Hugging Face and set `HF_TOKEN` to a token with read access.

```sh
bash tianyi/platforms/MLU_590/ponpoke_flux2_klein_9b_text_encoder/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ponpoke_flux2_klein_9b_text_encoder
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
