# Wan 2.2 I2Pee V4 on MetaX C500

I2Pee V4 is a pair of LoRAs for the high- and low-noise experts of Wan 2.2
image-to-video. Each adapter runs at strength 1. The workflow uses 40 UniPC
steps, switches experts at step 20, and outputs 81 frames at 480 × 832 and
16 fps. Both experts and the text encoder use FP16. The VAE uses BF16.

Run from the repository root with the shared C500 image and an allocated
render node.

Example input · [bear.jpg](../../../models/wan22_i2pee_v4/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan22_i2pee_v4/run.sh \
  --image /workspace/tianyi/models/wan22_i2pee_v4/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The launcher downloads the pinned weights on first use.
[Wan 2.2](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) · [V4 adapters](https://huggingface.co/obsxrver/wan2.2-i2v-blink-piss/tree/61bee84142c12a430fb90e8ea94aa90b172901fb)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2pee_v4
```

The evaluator generates 15 clips from the frozen reference images and prompts
and scores the ten VBench I2V dimensions on CPU.
[Evaluation](../../../../evaluation/vbench_i2v/README.md)
