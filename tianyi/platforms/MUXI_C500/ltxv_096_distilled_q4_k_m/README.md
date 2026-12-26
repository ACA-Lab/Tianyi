# LTXV 0.9.6 Distilled Q4_K_M on MetaX C500

LTX-Video animates a reference image from a text prompt. The distilled Q4_K_M checkpoint uses eight LCM steps and guidance 1 to generate 97 frames at 1216 × 704 and 24 fps. The C500 launcher uses the A100 workflow and reproduces its seeded LCM noise draws. [Published weights](https://huggingface.co/city96/LTX-Video-0.9.6-distilled-gguf/tree/f5ccd5ad1821ff03addbb1bc97a9f0829adc1026)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

Example input · [bear.jpg](../../../models/ltxv_096_distilled_q4_k_m/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltxv_096_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_096_distilled_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses the same 15 references, prompts, seeds and ten scoring dimensions as A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltxv_096_distilled_q4_k_m
```
