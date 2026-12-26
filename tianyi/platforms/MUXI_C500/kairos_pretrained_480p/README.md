# Kairos 4B Pretrained on MetaX C500

Kairos 4B Pretrained generates 640 × 480 videos from text. Each clip has 81 frames at 16 fps. Both platforms use 50 denoising steps, BF16, guidance 5 and seeded CPU noise. [Hugging Face checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-4B-480P-pretrained/tree/0afb530f52600f65b4184e75f5bb62fefb38f706) · [A100 runner](../../../models/kairos_pretrained_480p/README.md).

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated card's render node. On first use, the runner downloads the Kairos, Qwen2.5-VL AWQ and Wan2.1 VAE weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/kairos_pretrained_480p/run.sh \
    --prompt "A small robot sorts blocks on a table" --seed 42 \
    --output /outputs/kairos.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kairos_pretrained_480p
```

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) evaluates 15 frozen prompts with seeds 42 through 56. The archived 16-dimension scores were **0.593244** on C500 and **0.591414** on A100.
