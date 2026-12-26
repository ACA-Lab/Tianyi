# LTXV 0.9.5 Q3_K_S on MLU590

This image-to-video workflow uses the city96 Q3_K_S transformer, FP16 T5-XXL and the 0.9.5 BF16 VAE from Hugging Face. The shared A100 graph generates 97 frames at 768 × 512 with 30 Euler steps and CFG 3. It saves an animated WebP at quality 90 and encodes its frames at 24 fps in H.264. [Weights](https://huggingface.co/city96/LTX-Video-0.9.5-gguf/tree/bf43fb5d0e340b5791bdf217f785a418770d281b)

Example input · [bear.jpg](../../../models/ltxv_095_q3_k_s/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltxv_095_q3_k_s/run.sh \
  --image /workspace/tianyi/models/ltxv_095_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltxv_095/sample.mp4
```

The 15-video VBench I2V mean was **0.801501** on MLU590 and **0.821534** on A100. [Evaluation protocol and dataset](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_095_q3_k_s
```
