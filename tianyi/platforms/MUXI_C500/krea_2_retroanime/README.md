# Krea 2 Retroanime LoRA on MetaX C500

Retroanime is Krea's style adapter for Krea 2 Turbo. It generates 512 × 512
images using the BF16 base model and the published LoRA at its default
strength. Both platforms use model CPU offloading, eight FlowMatch Euler
steps, guidance 0 and a CPU seed.
[Retroanime adapter](https://huggingface.co/krea/Krea-2-LoRA-retroanime/tree/23336fcff3bac43028918a2df795fbb63fdc1ff3) ·
[Krea 2 Turbo weights](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

Accept the Krea 2 Turbo terms on Hugging Face and provide `HF_TOKEN`
for the first download. Run from the repository root with the shared
C500 image.

```sh
bash tianyi/platforms/MUXI_C500/krea_2_retroanime/run.sh \
  --prompt 'a deer grazing in a forest, purple retro anime style' \
  --seed 42 --output /outputs/krea-retroanime.png
```

The evaluator uses the same 100 GenEval prompts and seeds 42–141.
Both platforms scored 0.9625. [GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model krea_2_retroanime
```
