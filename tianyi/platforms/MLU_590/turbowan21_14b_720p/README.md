# TurboWan 2.1 14B 720P on MLU590

[TurboWan](https://huggingface.co/TurboDiffusion/TurboWan2.1-T2V-14B-720P) generates 81 frames at 1280 × 720 and 16 fps. Both platforms use the [same INT8 checkpoint and four-step sampler](../../../models/turbowan21_14b_720p/config.json) with sparse linear attention at a top-k ratio of 0.1.

## Inference

The shared MLU590 image runs the BF16 network and INT8 projections on the MLU. The host computes the FP64 sampling updates and draws noise from the A100 Philox sequence. Generate the sine and cosine tables once on an A100 and share the Hugging Face cache directory `tianyi/a100-sincos` with the MLU host.

```sh
python3 -m scripts.build_mlu590_sincos
```

On the MLU host, the first run downloads the transformer, [Wan VAE and UMT5 encoder](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/turbowan21_14b_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/turbowan21_14b_720p/sample.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 clips with seeds 42–56 and scores them on CPU. The mean over 16 dimensions was **0.699280** on MLU590 and **0.713236** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model turbowan21_14b_720p
```
