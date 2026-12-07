# Cosmos Reason1 on RoboVQA

```bash
python3 evaluation/robovqa/evaluate.py --model cosmos_reason1_7b
```

The [NVIDIA benchmark](https://huggingface.co/datasets/nvidia/Cosmos-Reason1-Benchmark/tree/dc73eeac52e2fba0ae237b82af5317911c5b0366) contains 110 RoboVQA questions across 101 clips. The evaluator preserves each question, samples video at 4 FPS and resets the generator to seed 1 per attempt. It uses the [official NVIDIA prompts, parser and accuracy script](https://github.com/nvidia-cosmos/cosmos-reason1/tree/b84a3fae3284c375bb0cefab7b53aeb1d5059ab6/examples/benchmark) with native Transformers generation.

The archived run answered **95/110** correctly (**86.36%**) with four independent A100 shards. The command above evaluates all questions sequentially on one A100 and writes the raw predictions and exact-match score to the run directory.

On C500, use the shared image and set `MUXI_RENDER_DEVICE` to your allocated render node. The archived single-card run answered **97/110** questions correctly. The same official scorer writes the predictions and exact-match score to `outputs/cosmos_reason1_7b/robovqa` by default.

```sh
python3 -m evaluation.robovqa.evaluate_MUXIC500 --model cosmos_reason1_7b
```
