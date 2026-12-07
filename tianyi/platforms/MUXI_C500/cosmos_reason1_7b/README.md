# Cosmos Reason1 7B

Cosmos Reason1 answers questions about events in a video. C500 uses the same BF16 checkpoint, SDPA attention, and 4 FPS video sampling as A100. [Published weights and processor](https://huggingface.co/nvidia/Cosmos-Reason1-7B/tree/375e24000b24baed78f4618d3dd779e47cd96323)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. Place a clip in the output directory, which the launcher maps to `/outputs` inside the container. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/cosmos_reason1_7b/run.sh \
  --video /outputs/clip.mp4 --prompt 'What does the robot move first?' \
  --output /outputs/answer.txt
```

The separate RoboVQA evaluator keeps all 110 questions and uses NVIDIA's prompts and answer parser. C500 answered 97 questions correctly and A100 answered 95. [Dataset and evaluation](../../../../evaluation/robovqa/README.md)

```sh
python3 -m evaluation.robovqa.evaluate_MUXIC500 --model cosmos_reason1_7b
```
