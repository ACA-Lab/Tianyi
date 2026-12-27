# HY-Motion 1.0 on Ascend 910B

Generate four seconds of motion at 30 fps under the [HY-Motion license](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/blob/4e426f5a1021cbcf7f375458c37b840ee7225229/License.txt). The runner downloads [HY-Motion](https://huggingface.co/tencent/HY-Motion-1.0), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [CLIP-L](https://huggingface.co/openai/clip-vit-large-patch14).

```bash
bash tianyi/platforms/Ascend_910B/hy_motion_1_0/run.sh \
  --prompt "A person raises both hands overhead and then lowers them." \
  --output-dir /outputs/motion
```

The [SSAE evaluation](../../../../evaluation/hy_motion_ssae/) renders 100 motions and scores 324 questions with [Qwen2.5-VL](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct).

```bash
python3 -m evaluation.hy_motion_ssae.evaluate_ascend910b --model hy_motion_1_0
```
