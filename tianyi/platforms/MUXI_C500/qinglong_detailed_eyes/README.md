# Qinglong Detailed Eyes on MetaX C500

Qinglong Detailed Eyes is a LoRA for Z-Image-Turbo. C500 shares the A100
BF16 pipeline and applies the adapter at strength 0.8. GenEval uses
512 × 512 output, eight FlowMatch Euler steps, guidance 0 and CPU seeds.
[Published checkpoint](https://huggingface.co/bdsqlsz/qinglong_DetailedEyes_Z-Image/tree/cf2ef7daebdb5c2c042ea09b59b429aeba1e3bb9)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/qinglong_detailed_eyes/run.sh \
  --prompt 'a close-up portrait in daylight' --seed 42 \
  --output /outputs/qinglong_detailed_eyes/portrait.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.94375** and A100 scored **0.96875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qinglong_detailed_eyes
```
