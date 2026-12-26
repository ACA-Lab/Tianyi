# Wan2.1 I2V 720p Q3_K_S on MLU590

This image-to-video workflow uses city96’s 14B Q3_K_S transformer, FP16 UMT5-XXL and the Wan2.1 VAE from Hugging Face. The shared A100 graph generates 49 frames at 720 × 1280 with 30 UniPC steps, CFG 5 and shift 5. The output is H.264 at 16 fps. The MLU590 run used one 80 GiB card. [Checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae)

Example input · [bear.jpg](../../../models/wan21_i2v_720p_q3_k_s/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_i2v_720p_q3_k_s/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_720p_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_720p/sample.mp4
```

The 15-video VBench I2V mean was **0.832785** on MLU590 and **0.833193** on A100. [Evaluation protocol and dataset](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_720p_q3_k_s
```
