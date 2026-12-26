# HunyuanWorld-Voyager on MLU590

[Voyager](https://huggingface.co/tencent/HunyuanWorld-Voyager/tree/ef280b832e98ce8aed249739ebd20da7556e2b2f)
generates a video from an image, a prompt and a camera path. This example pans
and zooms across a flat depth map. The [shared configuration](../../../models/hunyuanworld_voyager/config.json)
pins the checkpoint, HunyuanVideo-I2V VAE, LLaVA and CLIP on Hugging Face.

## Inference

One MLU590 runs the denoising and decoding
steps. Sequential offload keeps inactive layers in host memory. The sampler
uses 50 Euler steps, flow shift 7 and guidance 6. It drops the first four of
49 frames. The runner saves the RGB crop at 576 × 320 and 24 fps.

Example input · [bear.jpg](../../../models/hunyuanworld_voyager/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/hunyuanworld_voyager/run.sh \
  --image /workspace/tianyi/models/hunyuanworld_voyager/bear.jpg --seed 42 \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --output /outputs/voyager.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model hunyuanworld_voyager
```

The evaluator downloads the [15 VBench-I2V inputs](../../../../evaluation/vbench_i2v/fixtures.json)
and checks for 45 decoded frames per video. As in the A100 run, the score
averages nine dimensions and excludes camera motion. Results go to
`outputs/hunyuanworld_voyager/vbench-i2v15-mlu590/vbench_metrics.json`.
