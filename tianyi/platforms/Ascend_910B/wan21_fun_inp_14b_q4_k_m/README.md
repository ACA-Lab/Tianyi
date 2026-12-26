# Wan2.1-Fun-14B-InP Q4_K_M on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-Fun-14B-InP-gguf) from Hugging Face and generates 49 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_fun_inp_14b_q4_k_m/run.sh --image /workspace/tianyi/models/wan21_fun_inp_14b_q4_k_m/reference.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/wan21_fun_inp_14b_q4_k_m/sample.mp4
```

Evaluate the 15 [VBench I2V image and prompt pairs](../../../../evaluation/vbench_i2v/) across ten dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_fun_inp_14b_q4_k_m
```
