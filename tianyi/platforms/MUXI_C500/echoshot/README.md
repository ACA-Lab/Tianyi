# EchoShot on MetaX C500

EchoShot generates a video with three shots from one prompt. Both platforms use
the same weights, 50 flow-matching steps, guidance 5, shift 5, shot weights
10/6/8 and a seeded device generator. Each 832 × 480 clip decodes to 119 frames
at 16 fps. [Author code](https://github.com/JoHnneyWang/EchoShot/tree/792061cf16ec189920d6290f9158534860a0d454) · [EchoShot weights](https://huggingface.co/JonneyWang/EchoShot/tree/0ab3ec86a054b5751c4a9910d86fcd92307a0ab0) · [Wan2.1 weights](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card.
The launcher downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/echoshot/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/echoshot.mp4
```

## Evaluation

The frozen VBench subset uses 15 prompts and seeds 42 through 56. The archived
15-dimension macro scores were **0.653024** on C500 and **0.631725** on A100.
The protocol excludes color from the average. [VBench T2V](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model echoshot
```
