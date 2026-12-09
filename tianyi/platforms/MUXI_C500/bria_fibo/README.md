# Bria FIBO on MetaX C500

Bria FIBO generates images from text. It also supports structured JSON
prompts described in the model card. GenEval passes the prompts as text.
Both platforms use BF16, 1024 × 1024 output, 50 FlowMatch Euler steps,
guidance 5 and a GPU generator. Accept the model license on Hugging Face
and set `HF_TOKEN` before the first download.
[Published checkpoint](https://huggingface.co/briaai/FIBO/tree/7c7e00ca081f6cd24bbbd745d13cc214484c9199)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/bria_fibo/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/bria_fibo/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.75** and A100 scored **0.725**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bria_fibo
```
