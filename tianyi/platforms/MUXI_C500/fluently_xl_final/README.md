# Fluently XL Final on MetaX C500

Fluently XL Final is a text-to-image checkpoint based on SDXL.
The benchmark uses FP16, 768 × 768 output, 25 Euler ancestral steps,
guidance 5, a GPU generator and the model card’s negative prompt.
Accept the model license on Hugging Face and set `HF_TOKEN` before
the first download.
[Published checkpoint](https://huggingface.co/fluently/Fluently-XL-Final/tree/702ff88eefe04510f69707bb7bb960408b2674be)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/fluently_xl_final/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/fluently_xl_final/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.925**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fluently_xl_final
```
