# Wan14B T2V FusioniX FP16 on Ascend 910B

The runner downloads [FusioniX](https://huggingface.co/vrgamedevgirl84/Wan14BT2VFusioniX/tree/b9793a1f84727f2f69bdffecc2f50f0abfa746a6) and the [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d) from Hugging Face. Each clip has 81 frames at 1024 × 576 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan14b_t2v_fusionix_fp16/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan14b_t2v_fusionix_fp16
```
