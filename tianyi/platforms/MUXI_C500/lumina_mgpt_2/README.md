# Lumina-mGPT-2.0 on MetaX C500

Lumina-mGPT-2.0 generates image tokens with speculative Jacobi sampling.
The [shared inference code](../../../models/lumina_mgpt_2/infer.py) splits
the 32 BF16 transformer layers evenly across two cards. The MoVQGAN 270M
decoder runs in FP32 on the first card.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma.
The runner downloads [Lumina-mGPT-2.0](https://huggingface.co/Alpha-VLLM/Lumina-mGPT-2.0)
and [MoVQGAN](https://huggingface.co/ai-forever/MoVQGAN) from Hugging Face.
It generates a 768 × 768 image with guidance 4, temperature 1, image top-k
4096 and text top-k 10.

```sh
bash tianyi/platforms/MUXI_C500/lumina_mgpt_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) runs the
first 100 prompts with seeds 42–141 and averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lumina_mgpt_2
```
