# MoviiGen 1.1

```sh
GPU_ID=0,1 tianyi/models/moviigen_1_1/run.sh --prompt "A person swimming in the ocean." --output /outputs/movii.mp4
GPU_ID=0,1 python3 -m evaluation.vbench_t2v.evaluate --model moviigen_1_1
```

The archived A100 run uses the author's BF16 pipeline with two-rank FSDP and Ulysses. The first GPU computes the BF16 text contexts before sampling. It generates 33 frames at 480 × 320 and 16 fps with 12 UniPC steps, shift 5 and guidance scale 5. [Author code](https://github.com/ZulutionAI/MoviiGen1.1/tree/e9d5998a4425444836a20c282ec96251c0d837c5) · [Weights](https://huggingface.co/ZuluVision/MoviiGen1.1/tree/5c6e6177ed7b86432cf499fb3c9cfa1ea1ecfcf2)

The 15 frozen prompts scored **0.6409703840667854** across 16 VBench dimensions. The run uses one clip per prompt at the resolution and duration above. [VBench protocol](../../../evaluation/vbench_t2v/README.md)
