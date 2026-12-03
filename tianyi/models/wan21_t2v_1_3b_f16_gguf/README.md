# Wan2.1 T2V 1.3B F16 GGUF

Use the F16 GGUF transformer from the published variant collection with Wan's BF16 text encoder and FP32 VAE. The A100 run used model CPU offload, tiled VAE decoding and 50 UniPC steps at CFG 5. Each clip contains 81 frames at 832 × 480 and 16 fps. [F16 checkpoint](https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF/blob/5a512b15fc35d1b67a074cfe55a591be9e9ef9b5/Wan2.1-T2V-1.3B-F16.gguf) · [Generation settings](config.json)

```bash
bash tianyi/models/wan21_t2v_1_3b_f16_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_1_3b_f16_gguf/sample.mp4
```

The 15 frozen clips all decoded. The VBench mean across 16 dimensions was **0.722469**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_1_3b_f16_gguf
```
