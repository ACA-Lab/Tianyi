# KoolCogVideoX-2B on MLU590

[KoolCogVideoX-2B](https://huggingface.co/bertjiazheng/KoolCogVideoX-2b/tree/700b5285e7f4f9cb7c19a1a5ad9efb7806d8a4ed) generates a 49-frame video at 720 × 480 and 8 fps. Both platforms use 50 DDIM steps, guidance 6 and FP16 inference. The T5 feed-forward output weights stay in FP32.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The cache needs `freq1920.f32` for timestep embeddings as well as the sine and cosine tables for initial noise. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/kool_cogvideox_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/kool_cogvideox_2b/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model kool_cogvideox_2b
```

The evaluator uses 15 prompts and seeds 42 through 56. The mean across 16 VBench dimensions was 0.650704 on MLU590 and 0.658795 on A100.
