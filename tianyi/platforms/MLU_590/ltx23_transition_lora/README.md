# LTX-2.3 Transition LoRA on MLU590

Transition LoRA adds scene and subject transitions to LTX-2.3. The shared A100 workflow applies the distilled adapter at 0.5 and the transition adapter at 1.0. It generates 25 frames at 576 × 320 and 24 fps using eight Euler ancestral CFG++ steps, fixed sigmas and CFG 4.

The launcher downloads the [transition adapter](https://huggingface.co/joyfox/LTX-2.3-Transition-LORA/tree/685118b10fdc2aea63b47bbc6c395fe8c602db53), [base checkpoint and distilled adapter](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9), and [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37).

```sh
tianyi/platforms/MLU_590/ltx23_transition_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/transition.mp4
```

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_transition_lora
```

The evaluation uses the same 15 text prompts as A100. It scores the six dimensions from the repaired evaluation on CPU and the other ten on MLU590.
