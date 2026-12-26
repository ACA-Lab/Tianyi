# Sulphur 2 Base GGUF I2V on C500

Sulphur 2 animates a still image and generates its soundtrack. The [A100 workflow](../../../models/sulphur_2_base_gguf_i2v/workflow.json) uses [Q4_K_M weights](https://huggingface.co/vantagewithai/Sulphur-2-Base-GGUF) and a distilled LoRA at strength 0.7 for eight Euler ancestral CFG++ steps. It doubles the latent resolution and refines the result for three steps at strength 0.5 with seed 42.

The C500 adapter keeps the INT8 query and key groups and restores their scales before FP16 attention on MACA. The shared image contains the ComfyUI nodes. The first run downloads the seven model files from Hugging Face.

Example input · [bear.jpg](../../../models/sulphur_2_base_gguf_i2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sulphur_2_base_gguf_i2v/run.sh \
  --image /workspace/tianyi/models/sulphur_2_base_gguf_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/sulphur_2_base_gguf_i2v/sample.mp4
```

[Evaluate with VBench-I2V](../../../../evaluation/vbench_i2v/README.md) using 15 reference images and seeds 42 through 56. The mean over ten dimensions was **0.747794** on C500 and **0.767953** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model sulphur_2_base_gguf_i2v
```
