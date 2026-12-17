# CineScale 1.3B on MLU590

[CineScale](https://github.com/Eyeline-Labs/CineScale) adapts Wan 2.1 to generate high-resolution video from text. The MLU runner merges the [NTK20 LoRA](https://huggingface.co/Eyeline-Labs/CineScale) into the 1.3B model in BF16. It uses the [A100 settings](../../../models/cinescale_1_3b/config.json) and computes the double-precision time and rotary embeddings on CPU.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the base model and LoRA from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/cinescale_1_3b/run.sh --prompt 'a person swimming in ocean' --seed 42
```

The 50-step sampler writes a 1920 × 1088 clip at 15 fps to `outputs/cinescale.mp4`.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model cinescale_1_3b
```

The short VBench run generates one 17-frame clip for each of 15 prompts, using seeds 42 through 56. It averages 16 dimensions and saves the clips and scores under `outputs/cinescale_1_3b/vbench-t2v15-mlu590/`.
