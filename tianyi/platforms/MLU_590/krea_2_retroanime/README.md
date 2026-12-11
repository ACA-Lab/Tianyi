# Krea 2 Retroanime LoRA on MLU590

Retroanime is Krea’s style adapter for Krea 2 Turbo. The BF16 pipeline loads the adapter at strength 1 and generates 512 × 512 images with eight FlowMatch Euler steps, guidance 0 and a CPU seed generator. The same base weights download from ModelScope. The adapter, text encoder and VAE download from Hugging Face. [Adapter](https://huggingface.co/krea/Krea-2-LoRA-retroanime/tree/23336fcff3bac43028918a2df795fbb63fdc1ff3) · [Sampling settings](../../../models/krea_2_retroanime/config.json)

```sh
bash tianyi/platforms/MLU_590/krea_2_retroanime/run.sh --prompt 'a deer grazing in a forest, purple retro anime style' --seed 42 --output /outputs/krea_2_retroanime/deer.png
```

GenEval generates the shared 100 prompts on MLU590 and scores them on CPU. Both MLU590 and A100 scored **0.9625**. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_retroanime
```
