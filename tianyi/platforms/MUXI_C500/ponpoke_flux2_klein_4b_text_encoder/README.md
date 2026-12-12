# Ponpoke FLUX.2-klein-4B Text Encoder on MetaX C500

Ponpoke supplies a Qwen3 text encoder and tokenizer for FLUX.2-klein-4B.
The [A100 pipeline](../../../models/ponpoke_flux2_klein_4b_text_encoder/)
keeps the original image transformer and VAE. All three components run in
BF16 on one card. Each 1024 × 1024 image takes four steps with guidance 1.

## Inference

Accept the [encoder access terms](https://huggingface.co/ponpoke/flux2-klein-4b-uncensored-text-encoder/tree/633217e588e4c0bc76619052e05d3ce0e057cd83)
and set `HF_TOKEN` for the first download. Follow the
[C500 setup](../whitebox_cartoonizer/README.md) to select a card. The runner
downloads the encoder and [Klein base](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)
into the shared Hugging Face cache.

```sh
bash tianyi/platforms/MUXI_C500/ponpoke_flux2_klein_4b_text_encoder/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ponpoke-klein-4b.png
```

## Evaluation

[GenEval100](../../../../evaluation/geneval/README.md) uses device seeds
42–141 and scores the first 100 prompts on the selected card.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ponpoke_flux2_klein_4b_text_encoder
```
