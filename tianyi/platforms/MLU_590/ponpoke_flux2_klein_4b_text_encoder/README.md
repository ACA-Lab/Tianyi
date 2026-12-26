# Ponpoke FLUX.2-klein-4B on MLU590

This text-to-image model pairs the distilled FLUX.2-klein-4B pipeline with Ponpoke's Qwen3 text encoder and tokenizer. It downloads the pinned [base](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) and [encoder](https://huggingface.co/ponpoke/flux2-klein-4b-uncensored-text-encoder/tree/633217e588e4c0bc76619052e05d3ce0e057cd83) from Hugging Face. All learned components run in BF16 on one MLU590. The shared sampling configuration uses 1024 × 1024 output, four steps and guidance 1.0.

## Inference

Accept the encoder repository terms on Hugging Face and set `HF_TOKEN` to a token with read access.

```sh
bash tianyi/platforms/MLU_590/ponpoke_flux2_klein_4b_text_encoder/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ponpoke_flux2_klein_4b_text_encoder
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
