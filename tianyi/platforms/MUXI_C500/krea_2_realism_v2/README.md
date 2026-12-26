# Krea 2 Realism V2 on MetaX C500

Krea 2 Realism V2 adapts Krea 2 Turbo for photorealistic text-to-image
generation. Both platforms merge the LoKr adapter at scale 1.5, within
the author's recommended range. They use BF16, model CPU offloading,
512 × 512 images, eight steps, guidance 0, a 512-token limit and a CPU seed.
[Realism V2 adapter](https://huggingface.co/RudySen/Krea2-realism-V2/tree/ad6f07e426303e7087d215362dbc057b0073dca3) ·
[Krea 2 Turbo weights](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Accept the Krea 2 Turbo terms on Hugging Face and provide `HF_TOKEN` for
the first download. Run from the repository root with the shared C500 image.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_realism_v2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/krea-realism.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. After
aligning the adapter scale and prompt encoding, mean category accuracy
was 0.93750 on A100 and 0.95625 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_realism_v2
```
