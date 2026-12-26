# Wan2.1 T2V 1.3B on MLU590

[Wan2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) turns a text prompt into a video using the [author’s native sampler](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315). The first run downloads the transformer, UMT5 encoder, tokenizer and VAE from Hugging Face.

## Inference

Run from the repository root. The [shared settings](../../../models/wan21_native_t2v_1_3b/config.json) use 50 UniPC steps, shift 8 and guidance 6. The output contains 81 frames at 832 × 480 and 16 fps.

```sh
bash tianyi/platforms/MLU_590/wan21_native_t2v_1_3b/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_native_t2v_1_3b/sample.mp4
```

The encoder, denoiser and VAE run on one MLU590. Inactive components move to host memory. The CPU computes the double-precision positional embeddings and solves the small UniPC coefficient systems.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_native_t2v_1_3b
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The three CLIP dimensions run on MLU590 and the other 13 run on CPU. The 16-dimension mean was **0.715678** on MLU590 and **0.710797** on A100.
