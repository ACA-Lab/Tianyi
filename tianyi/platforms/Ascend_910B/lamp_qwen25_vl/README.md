# LAMP Qwen2.5-VL on Ascend 910B

[LAMP](https://huggingface.co/burakkizil/LAMP-Qwen-2.5-VL) writes a camera motion program and its parsed tags. [Motion21](../../../../evaluation/lamp_motion21/) checks translation and rotation on 21 prompts.

```sh
bash tianyi/platforms/Ascend_910B/lamp_qwen25_vl/run.sh --prompt 'Move the camera straight forward without rotating. Generate Camera Tags: ' --output-dir /outputs/lamp
python3 evaluation/lamp_motion21/evaluate_ascend910b.py
```
