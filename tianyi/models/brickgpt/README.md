# BrickGPT

Generate a brick structure in LDraw and plain text on one A100. The program downloads the BrickGPT adapter from Hugging Face and the Llama 3.2 1B Instruct base from ModelScope. [Model card](https://huggingface.co/AvaLovelace/BrickGPT) · [StableText2Brick evaluation](../../../evaluation/stable_text2brick/)

```sh
bash scripts/run_a100.sh a100-cu124-brickgpt python -m tianyi.models.brickgpt.infer --prompt 'A circular surface supported by three robust legs beneath.' --output-dir /outputs/brickgpt
```
