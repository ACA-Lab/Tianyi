# Lucy-Edit-Dev

[M000473](https://huggingface.co/decart-ai/Lucy-Edit-Dev) edits an input video from a text prompt. The A100 profile downloads the pinned weights on first use.

Example input · [road-motion.mp4](road-motion.mp4)

```bash
scripts/run_a100.sh a100-cu124-py310 python -m tianyi.models.lucy_edit_dev.infer \
  --video /workspace/tianyi/models/lucy_edit_dev/road-motion.mp4 --prompt "Make the sky golden at sunset" --output output.mp4
```

See [FiVE-Bench](../../../evaluation/fivebench/) for the 100-video evaluation.
