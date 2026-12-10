# Cosmos Reason1 7B

Ask a question about a local video using the [NVIDIA Cosmos-Reason1 checkpoint](https://huggingface.co/nvidia/Cosmos-Reason1-7B/tree/375e24000b24baed78f4618d3dd779e47cd96323). Inference uses BF16 and SDPA on one A100.

Example input · [road-motion.mp4](road-motion.mp4)

```bash
bash tianyi/models/cosmos_reason1_7b/run.sh --video /workspace/tianyi/models/cosmos_reason1_7b/road-motion.mp4 --prompt 'What is visible beyond the bend in the road?' --output /outputs/answer.txt
```

The [RoboVQA evaluation](../../../evaluation/robovqa/) uses NVIDIA's multiple-choice prompts and parser.
