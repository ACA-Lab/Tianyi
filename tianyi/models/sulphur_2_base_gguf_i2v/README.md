# Sulphur 2 Base GGUF I2V

The Q4_K_M image-to-video workflow generates video and audio together. It applies the distilled LoRA at strength 0.7 for eight Euler ancestral CFG++ steps, upscales the video latents 2×, then refines with three steps at strength 0.5 and seed 42. [Quantized weights](https://huggingface.co/vantagewithai/Sulphur-2-Base-GGUF/tree/b5f8a0caffa2e42e5acfcb4b3bbf4f6572fb580d) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/sulphur_2_base_gguf_i2v/run.sh --image /workspace/tianyi/models/sulphur_2_base_gguf_i2v/bear.jpg --prompt 'A bear fishing in a stream' --seed 42 --output /outputs/sulphur_2_base_gguf_i2v/sample.mp4
```

Run `M002153-i2v-03` used one A100. All 15 clips decoded to 241 frames at 24 fps. Fourteen measured 1024 × 1024 and one measured 960 × 960. The mean across the 10 VBench-I2V dimensions was **0.767953**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model sulphur_2_base_gguf_i2v
```
