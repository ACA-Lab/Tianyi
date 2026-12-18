# AnimeGen T2V Q6_K on MLU590

[AnimeGen](https://huggingface.co/NullpoLab/AnimeGen-T2V-GGUF) generates anime clips from text. The launcher downloads the two Q6_K experts, Lightning adapters, text encoder and VAE from the [Hugging Face revisions used on A100](../../../models/animegen_t2v_q6_k/config.json).

## Inference

```bash
bash tianyi/platforms/MLU_590/animegen_t2v_q6_k/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The high-noise expert runs four Euler steps with the Lightning adapter at strength 2. The low-noise expert continues for four steps at strength 1 without adding noise. Both stages use CFG 1 and shift 3. ComfyUI saves 81 frames at 832 × 480 as animated WebP (quality 95). The launcher converts them to H.264 at 16 fps.

## VBench

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model animegen_t2v_q6_k
```

The evaluator uses seeds 42–56 for the 15 prompts and reports the mean across 16 VBench dimensions.
