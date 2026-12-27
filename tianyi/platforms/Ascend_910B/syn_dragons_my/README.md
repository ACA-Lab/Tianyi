# Syn-dragonsMY on Ascend 910B

Use the [Syn-dragonsMY decoder](https://huggingface.co/Finisha-LLM/Syn-dragonsMY) to generate a round or oval egg in a chosen color.

```bash
bash tianyi/platforms/Ascend_910B/syn_dragons_my/run.sh --shape oval --color '#C15427' --seed 42 --output /outputs/egg.png
```

Measure shape accuracy and RGB error for [50 colors and two shapes](../../../../evaluation/syn_dragons_control/).

```bash
bash tianyi/platforms/Ascend_910B/syn_dragons_my/run.sh --evaluate
```
