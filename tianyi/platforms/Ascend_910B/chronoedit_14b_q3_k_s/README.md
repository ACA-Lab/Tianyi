# ChronoEdit 14B Q3_K_S on Ascend 910B

The first run downloads [ChronoEdit](https://huggingface.co/QuantStack/ChronoEdit-14B-GGUF/tree/9a286c72e292ac9efa9e88c84cd1c95c11b3ec73) and the [Wan encoders and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). Each transition has five 720 × 720 frames at 5 fps.

```bash
bash tianyi/platforms/Ascend_910B/chronoedit_14b_q3_k_s/run.sh \
  --image /workspace/tianyi/models/chronoedit_14b_q3_k_s/reference.png \
  --prompt "Add bubbles around the mug." --seed 42 --output /outputs/transition.mp4
```

Score the 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/) on CPU using the five-frame proxy.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model chronoedit_14b_q3_k_s
```
