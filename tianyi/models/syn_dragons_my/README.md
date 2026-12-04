# Syn-dragonsMY

Generate a dragon egg with a round or oval shape and an RGB color. The VAE decoder runs on CPU as in the archived test. [Model card](https://huggingface.co/Finisha-LLM/Syn-dragonsMY) · [Control evaluation](../../../evaluation/syn_dragons_control/)

```sh
bash scripts/run_a100.sh a100-cu124-py310-cpu python -m tianyi.models.syn_dragons_my.infer --shape oval --color '#C15427' --output /outputs/egg.png
```
