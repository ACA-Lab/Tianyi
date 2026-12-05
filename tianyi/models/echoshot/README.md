# EchoShot

EchoShot generates three shots on one A100. The runner downloads the pinned author code and weights, repeats the prompt across the three numbered shots and decodes 119 frames at 832 × 480 and 16 fps. [Author code](https://github.com/JoHnneyWang/EchoShot/tree/792061cf16ec189920d6290f9158534860a0d454) · [Weights and sampling](config.json)

```bash
bash tianyi/models/echoshot/run.sh --prompt 'A person walks through a park' --output /outputs/park.mp4
python3 evaluation/vbench_t2v/evaluate.py --model echoshot
```

The 15-prompt VBench subset scored **0.631725** over 15 defined dimensions. The color judge detected no bicycle in the color fixture and had a zero denominator, so this run records color as undefined and omits it from the mean. The subset measures general video generation and uses one clip per prompt.
