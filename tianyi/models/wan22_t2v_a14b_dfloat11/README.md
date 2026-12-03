# Wan2.2 T2V A14B DFloat11

Both denoisers use CPU offload and DFloat11 weight decompression. The 40-step run used guidance 4 for high noise and 3 for low noise, with the Wan VAE in FP32. [High-noise checkpoint](https://huggingface.co/DFloat11/Wan2.2-T2V-A14B-DF11/tree/93a563498020e21a87c615a0ce8ad6eddca1ea51) · [Low-noise checkpoint](https://huggingface.co/DFloat11/Wan2.2-T2V-A14B-2-DF11/tree/7ef87452093e3d117d098b89af62e8ddc1924b12)

```sh
bash tianyi/models/wan22_t2v_a14b_dfloat11/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_t2v_a14b_dfloat11/sample.mp4
```

Run `M000493-t2v-08` generated 15 videos on one A100. Each decoded at 1280 × 720, 81 frames and 16 fps. The mean across 16 VBench dimensions was **0.699066**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_t2v_a14b_dfloat11
```
