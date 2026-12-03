# Nitro-E

AMD’s distilled E-MMDiT runs on one A100 in BF16 at 512 × 512. The evaluated configuration uses four FlowMatch Euler steps, guidance 0, the author's caption cleaning and a CUDA random generator. The launcher uses PyTorch 2.6 with CUDA 12.4, Diffusers 0.32.2 and Transformers 4.51.3. [Checkpoint](https://huggingface.co/amd/Nitro-E/tree/3ad0c9fd2087ac6f99f26db5318837aa1c7fe385) · [Author source](https://github.com/AMD-AGI/Nitro-E/tree/636c6645b0e933db9a299c45043c41604fe3fef9)

```sh
bash tianyi/models/nitro_e/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M000138-t2i-4958` accepted 80/80 single-object and 15/20 two-object images for a GenEval100 score of **0.875**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nitro_e
```
