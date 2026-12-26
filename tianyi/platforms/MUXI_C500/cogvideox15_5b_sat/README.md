# CogVideoX 1.5 5B SAT on C500

CogVideoX animates a reference image from a text prompt. This adapter runs the [author's SAT sampler](https://github.com/zai-org/CogVideo/tree/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/sat) with the [I2V checkpoint, T5 and VAE](https://huggingface.co/zai-org/CogVideoX1.5-5B-SAT). It uses BF16, 50 steps and dynamic guidance with scale 6 and exponent 5. The transformer and T5 move to CPU before decoding.

Example input · [reference.jpg](../../../models/cogvideox15_5b_sat/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/cogvideox15_5b_sat/run.sh \
  --image /workspace/tianyi/models/cogvideox15_5b_sat/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/video.mp4
```

The [VBench-I2V evaluation](../../../../evaluation/cogvideox15_sat_vbench/README.md) keeps all 20 frames at 16 fps and scores the first 16 frames of each of 15 clips. This proxy scored **0.786515** on C500 and **0.753831** on A100.

```sh
python3 -m evaluation.cogvideox15_sat_vbench.evaluate_MUXIC500
```
