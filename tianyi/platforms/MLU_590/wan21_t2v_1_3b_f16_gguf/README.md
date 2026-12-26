# Wan2.1 T2V 1.3B F16 GGUF on MLU590

This text-to-video model pairs the [F16 GGUF transformer](https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF/tree/5a512b15fc35d1b67a074cfe55a591be9e9ef9b5) with the [Wan2.1 tokenizer, UMT5 encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b). Both platforms use 50 UniPC steps and guidance 5 to generate 81 frames at 832 × 480 and 16 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once for the initial noise. The runner downloads the weights from Hugging Face. UMT5 runs in BF16 and the VAE in FP32 on the MLU. The CPU holds inactive components and solves the 2 × 2 systems for the UniPC coefficients.

```sh
bash tianyi/platforms/MLU_590/wan21_t2v_1_3b_f16_gguf/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_1_3b_f16_gguf/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_t2v_1_3b_f16_gguf
```

VBench scores 15 clips across 16 dimensions. The recorded means were 0.722049 on MLU590 and 0.722469 on A100.
