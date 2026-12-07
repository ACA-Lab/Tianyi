# PIQA physical commonsense

The benchmark uses 100 questions from the 1,838-row PIQA validation split. It samples without replacement using Python’s random seed 42, then sorts the selected row indices. [PIQA validation data](https://huggingface.co/datasets/lighteval/piqa/tree/41782e6bf0ef7de82a2ca8a9feb1dca042837fae) · [PIQA project](https://yonatanbisk.com/piqa/)

The model sees the prompt `Question: {goal}\nAnswer:` followed by a space and one proposed solution. Each solution is scored by summing its token log probabilities and dividing by its number of characters. The higher score wins, with ties going to the first solution. The evaluation writes both scores and the predicted label for every question and reports the fraction answered correctly.

```sh
python3 evaluation/piqa/evaluate.py --model llama_mesh
```

On C500, use the shared image with `MUXI_RENDER_DEVICE` set to your allocated render node. The evaluator downloads the same PIQA split and writes the scores and accuracy to `outputs/<model>/piqa` by default.

```sh
python3 -m evaluation.piqa.evaluate_MUXIC500 --model llama_mesh
python3 -m evaluation.piqa.evaluate_MUXIC500 --model shapellm_7b_omni
```
