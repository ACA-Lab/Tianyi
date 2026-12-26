# Kairos Robot 4B Distilled on MetaX C500

Kairos Robot 4B Distilled generates 640 × 480 videos from text. Each clip has 81 frames at 16 fps. The distilled model uses the author's four-step sampling schedule. The runner uses BF16 and the same [Hugging Face checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-robot-4B-480P-distilled/tree/2bd664a08c1db64a9c38eea38f6d6ab58b379b5f) as the [A100 runner](../../../models/kairos_robot_distilled_480p/README.md).

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated card's render node. On first use, the runner downloads the Kairos, Qwen2.5-VL AWQ and Wan2.1 VAE weights.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/kairos_robot_distilled_480p/run.sh \
    --prompt "A small robot sorts blocks on a table" --seed 42 \
    --output /outputs/kairos.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model kairos_robot_distilled_480p
```

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) evaluates 15 frozen prompts with seeds 42 through 56. Across 16 dimensions, the C500 rerun scored **0.623565** and the archived A100 run scored **0.630079**.
