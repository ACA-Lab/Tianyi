# LAMP Qwen2.5-VL

Generate a camera motion program from a text prompt on one A100. The checkpoint is downloaded from Hugging Face. [Model card](https://huggingface.co/burakkizil/LAMP-Qwen-2.5-VL) · [Motion21 evaluation](../../../evaluation/lamp_motion21/)

```sh
bash scripts/run_a100.sh a100-cu124-lamp python -m tianyi.models.lamp_qwen25_vl.infer --prompt 'Move the camera straight forward without rotating. Generate Camera Tags: ' --output-dir /outputs/lamp
```
