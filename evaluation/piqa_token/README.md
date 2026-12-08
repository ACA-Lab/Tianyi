# PIQA with llama.cpp

This run uses the same 100 validation questions and seed 42 as the character-normalized evaluation. The llama.cpp multiple-choice backend finds the longest token prefix shared by both solutions and averages the conditional log probabilities over each solution’s remaining tokens. It chooses the solution with the higher mean. [PIQA sampling and data](../piqa/README.md) · [llama.cpp scoring implementation](https://github.com/ggml-org/llama.cpp/blob/3ee6382d48b07b31e64983969c16019490e19740/examples/perplexity/perplexity.cpp)

```sh
python3 evaluation/piqa_token/evaluate.py --model llama_mesh_q4_k_m
```

The output records both normalized log probabilities, the predicted answer and the official validation label for each example.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the allocated render node and run the same questions
with the shared C500 image. The evaluator writes `predictions.json` and
`metrics.json` under `outputs/llama_mesh_q4_k_m/piqa-muxic500/`.

```sh
python3 -m evaluation.piqa_token.evaluate_MUXIC500
```
