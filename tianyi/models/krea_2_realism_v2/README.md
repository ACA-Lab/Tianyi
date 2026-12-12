# Krea 2 Realism V2

Load the Krea 2 Turbo Diffusers checkpoint and merge the Realism V2 LoKr into 256 transformer weights at scale 1.5, the lower end of the author’s recommended range. The aligned A100 run used BF16, model CPU offloading, 512 × 512 images, eight steps and guidance 0. Accept the Turbo publisher’s terms and provide `HF_TOKEN` for access. [Realism V2](https://huggingface.co/RudySen/Krea2-realism-V2/tree/ad6f07e426303e7087d215362dbc057b0073dca3) · [Turbo base](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7)

## Inference

```sh
bash tianyi/models/krea_2_realism_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_realism_v2/bench.png
```

## Evaluation

GenEval accepted 78/80 single-object and 18/20 two-object outputs, a category mean of **0.93750** over 100 prompts with CPU seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_realism_v2
```
