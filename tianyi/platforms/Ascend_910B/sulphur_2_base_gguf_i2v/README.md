# Sulphur 2 Base GGUF I2V on Ascend 910B

The [A100 workflow](../../../models/sulphur_2_base_gguf_i2v/workflow.json) uses the [Q4_K_M checkpoint](https://huggingface.co/vantagewithai/Sulphur-2-Base-GGUF) to generate 241 frames at 24 fps with audio.

```sh
bash tianyi/platforms/Ascend_910B/sulphur_2_base_gguf_i2v/run.sh --image /workspace/tianyi/models/sulphur_2_base_gguf_i2v/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/sulphur_2_base_gguf_i2v/sample.mp4
```

Score the 15 [VBench-I2V clips](../../../../evaluation/vbench_i2v/) across ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model sulphur_2_base_gguf_i2v
```
