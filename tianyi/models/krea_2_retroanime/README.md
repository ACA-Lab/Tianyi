# Krea 2 Retroanime LoRA

Generate 512 × 512 images with the publisher’s Retroanime adapter on the original Krea 2 Turbo transformer. The run used BF16, model CPU offloading, eight FlowMatch Euler steps and guidance 0. Accept the Krea 2 Turbo base terms and set `HF_TOKEN` before downloading. [Adapter](https://huggingface.co/krea/Krea-2-LoRA-retroanime/tree/23336fcff3bac43028918a2df795fbb63fdc1ff3) · [Base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

```sh
bash tianyi/models/krea_2_retroanime/run.sh --prompt 'a deer grazing in a forest, purple retro anime style' --seed 42 --output /outputs/krea_2_retroanime/deer.png
```

One A100 generated 100 images with the original GenEval captions. The evaluator accepted 78/80 single-object and 19/20 two-object images for a mean category accuracy of **0.9625**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_retroanime
```
