# Wan2.1-Fun-14B-InP on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-InP) from Hugging Face and generates 49 frames at 640 × 384 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_fun_14b_inp/run.sh --image /workspace/tianyi/models/wan21_fun_14b_inp/bear.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/wan21_fun_14b_inp/sample.mp4
```

Evaluate the 15 [VBench I2V image and prompt pairs](../../../../evaluation/vbench_i2v/) across ten dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_fun_14b_inp
```
