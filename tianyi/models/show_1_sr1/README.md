# Show-1 SR1

The A100 evaluation used the full Show-1 cascade with SR1 as the video super-resolution stage. It produced 29 frames at 576 × 320 and 8 fps on one GPU. Set `HF_TOKEN` to a Hugging Face token with access to the DeepFloyd image upscaler. [Author implementation](https://github.com/showlab/Show-1/tree/35a71b6b107d7b73b730d26eeaacf64aa0e58d39) · [DeepFloyd IF-II-L](https://huggingface.co/DeepFloyd/IF-II-L-v1.0) · [Checkpoint revisions and sampling](config.json)

```bash
bash tianyi/models/show_1_sr1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
python3 evaluation/vbench_t2v/evaluate.py --model show_1_sr1
```

The archived 15-video VBench score for the cascade is **0.699374**, the mean of 16 dimensions.
