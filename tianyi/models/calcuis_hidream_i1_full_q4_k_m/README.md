# calcuis HiDream-I1 Full Q4_K_M

Generate 1024 × 1024 images on one A100 with all six files from the calcuis GGUF checkpoint. Its four text encoders use the HiDream loader and a Llama vocabulary size of 128,320. The archived run used 25 Euler steps, the beta schedule and CFG 5. [GGUF files](https://huggingface.co/calcuis/hidream-gguf/tree/236df9d1b6b1de1b5340853636650e30bed4c059) · [Workflow](workflow.json)

```sh
bash tianyi/models/calcuis_hidream_i1_full_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/calcuis_hidream_i1_full_q4_k_m/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model calcuis_hidream_i1_full_q4_k_m
```
