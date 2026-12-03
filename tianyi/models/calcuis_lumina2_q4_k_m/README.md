# Calcuis Lumina 2 Q4_K_M

Load the author’s Lumina 2 Q4_K_M transformer with the Calcuis GGUF node, the FP16 Gemma 2 2B text encoder and FP8 VAE. The archived run used one A100, 1024 × 1024, 25 `res_multistep` steps on the `simple` schedule, CFG 4 and shift 6. [Publisher files](https://huggingface.co/calcuis/lumina-gguf/tree/7e594eee76ffffdcc7240c81eb9686b73751481a) · [Workflow](workflow.json)

```sh
bash tianyi/models/calcuis_lumina2_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/calcuis_lumina2_q4_k_m/bench.png
```

GenEval accepted 74/80 single-object images and 12/20 two-object images. Mean category accuracy was **0.7625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model calcuis_lumina2_q4_k_m
```
