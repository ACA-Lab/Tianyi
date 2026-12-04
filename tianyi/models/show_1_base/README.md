# Show-1 Base

The archived A100 run used all five stages of the Show-1 cascade on one GPU. It produced 29 frames at 576 × 320 and 8 fps. Set `HF_TOKEN` to a Hugging Face token with access to the DeepFloyd image upscaler. [Shared implementation and checkpoint revisions](../show_1_sr1/)

```bash
bash tianyi/models/show_1_base/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/show-1.mp4
python3 evaluation/vbench_t2v/evaluate.py --model show_1_base
```

The archived 15-video VBench score is **0.699374**, the mean of 16 dimensions.
