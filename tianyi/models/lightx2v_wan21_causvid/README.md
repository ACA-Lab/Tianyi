# LightX2V Wan2.1 14B CausVid

Three causal fragments are joined into a 225-frame clip. The recorded nine-step schedule uses shift 8, guidance 6, BF16 CPU offload and PyTorch SDPA. The output is 832 × 480 at 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-CausVid/tree/29a7a80e2d758c2b62448529361513100e98db3b) · [Sampling settings](sampling.json)

```sh
bash tianyi/models/lightx2v_wan21_causvid/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/lightx2v_wan21_causvid.mp4
```

The one-A100 evaluation produced 15 videos and scored **0.672630** across the 16 VBench T2V dimensions. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model lightx2v_wan21_causvid
```
