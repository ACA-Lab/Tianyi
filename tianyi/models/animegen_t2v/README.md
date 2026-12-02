# AnimeGen T2V

The two AnimeGen denoisers use their matching high- and low-noise Lightning adapters at weights 2.0 and 1.0. The denoisers use FP8 storage and BF16 compute, with a separate FP32 VAE. Eight flow-matching Euler steps at shift 3.0 and guidance 1.0 produce 81 frames at 832 × 480. [Author checkpoint](https://huggingface.co/aidealab/AnimeGen-T2V/tree/ea04305bca418d988e4924a92a1e8ff67cb29a68)

```sh
bash tianyi/models/animegen_t2v/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animegen_t2v/sample.mp4
```

All 15 videos from `M000049-t2v-24` decoded at 16 fps on one A100. The mean over the 16 VBench dimensions was **0.712843**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animegen_t2v
```
