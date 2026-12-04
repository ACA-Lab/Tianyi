# VideoCrafter2

The archived A100 run used the author's FP32 LVDM pipeline on one GPU, with 50 DDIM steps, eta 1 and CFG 12. It generated 16 frames at 512 × 320. The model receives a conditioning FPS of 28 and the author encoder writes the clip at 10 fps. [Author source](https://github.com/AILab-CVC/VideoCrafter/tree/f6c7f7f28f71d3069a9ee0e002d2f4b019eb78f6) · [Checkpoint](https://huggingface.co/VideoCrafter/VideoCrafter2/tree/7b4079838622fcba3fc2c9575210df3ed1cb8d69)

```bash
bash tianyi/models/videocrafter2/run.sh --prompt 'a person swimming in ocean'
python3 evaluation/vbench_t2v/evaluate.py --model videocrafter2
```

The archived VBench score is **0.692638**, the macro mean of 16 dimensions on the frozen 15-prompt subset.
