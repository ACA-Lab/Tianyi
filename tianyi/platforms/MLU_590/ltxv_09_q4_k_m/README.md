# LTXV 0.9 Q4_K_M on MLU590

This image-to-video workflow animates a reference image. It downloads the Q4_K_M transformer, FP16 T5-XXL and BF16 VAE from Hugging Face. The shared workflow uses 30 res_multistep steps and CFG 3 to generate 97 frames at 768 × 512, then encodes the video at 24 fps in H.264. The MLU590 run used one 80 GiB card. [Weights](https://huggingface.co/city96/LTX-Video-gguf/tree/5483c60ee17af446cbbdb95a939946ae4747b648)

Example input · [bear.jpg](../../../models/ltxv_09_q4_k_m/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltxv_09_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_09_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltxv_09/sample.mp4
```

The 15-video VBench I2V mean was **0.796019** on MLU590 and **0.795413** on A100. [Evaluation protocol and dataset](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_09_q4_k_m
```
