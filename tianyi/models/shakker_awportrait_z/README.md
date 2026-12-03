# Shakker AWPortrait-Z

Generate 512 × 512 images with the AWPortrait-Z adapter and Z-Image-Turbo. The benchmark used 9 steps, guidance 0, a CPU generator and model CPU offload on one A100. The checkpoint omits its LoRA alpha tensors. As in the archived run, each alpha takes the rank of its paired down projection, giving scale 1. [Adapter](https://huggingface.co/Shakker-Labs/AWPortrait-Z/tree/9f264c4784cf3a9be4ba4769b9bb516d84905365) · [Configuration](config.json)

```sh
bash tianyi/models/shakker_awportrait_z/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_awportrait_z/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.91875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model shakker_awportrait_z
```
