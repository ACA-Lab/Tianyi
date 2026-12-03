# Krea 2 M87

M87 runs on Krea 2 Turbo with the author's DiffSynth loader. It prepends `--preview, ` to each prompt and uses LoRA alpha 0.8, 1024 × 1024 images, BF16, eight steps, CFG 1 and scheduler shift 1.15 on one A100. The Turbo checkpoint requires Hugging Face access. [M87 checkpoint](https://huggingface.co/mgwr/M87/tree/4bce600ed864c17aef59b019073e0a5e24359c2d) · [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo)

```sh
bash tianyi/models/krea_2_m87/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_m87/bench.png
python3 evaluation/geneval/evaluate.py --model krea_2_m87
```

GenEval accepted 79 of 80 single-object images and 19 of 20 two-object images. The category mean was **0.96875**. [Evaluation](../../../evaluation/geneval)
