# calcuis HiDream-I1 Full Q4_K_M on MLU590

HiDream-I1 Full is a text-to-image model. The calcuis Q4_K_M workflow generates 1024 × 1024 images in 25 Euler steps with the beta schedule and CFG 5. The MLU590 launcher uses ComfyUI 0.30.0 with PyTorch attention and downloads the six pinned GGUF files. [Weights](https://huggingface.co/calcuis/hidream-gguf/tree/236df9d1b6b1de1b5340853636650e30bed4c059)

## Inference

Run from the repository root with the shared MLU590 image. The command writes `outputs/bench.png` by default.

```sh
bash tianyi/platforms/MLU_590/calcuis_hidream_i1_full_q4_k_m/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval downloads the official prompt set and scores its first 100 prompts. The archived MLU590 run scored **0.975**, with 80/80 single-object and 19/20 two-object images correct. Results are written under `outputs/calcuis_hidream_i1_full_q4_k_m/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model calcuis_hidream_i1_full_q4_k_m
```
