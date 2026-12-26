# Krea 2 Realism LoRA on MetaX C500

Krea 2 Realism LoRA gives Krea 2 Turbo a candid photographic style. It accepts plain descriptions without a trigger word. C500 uses the same BF16 weights and sampling settings as A100, with eight steps, guidance 0, and an output size of 1280 × 1600. [Adapter](https://huggingface.co/gokaygokay/Krea-2-Realism-LoRA/tree/32f0436ac10e985134364e7555898c9f121a46ce) · [Base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. Accept the base model's terms and set `HF_TOKEN` so the launcher can download the weights.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_realism_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the same 100 captions and seeds as A100. It reports the mean of the single-object and two-object accuracies. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_realism_lora
```
