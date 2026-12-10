# HyperMotion

Generate portrait videos from a reference image, a pose video and a prompt. The archived run generated 15 clips on two A100s, with one GPU per worker. It used 15 denoising steps at 480 × 832 and saved 32 frames at 16 FPS per clip.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [full-person.jpg](full-person.jpg) · [dancer-pose.mp4](dancer-pose.mp4)

```bash
scripts/run_a100.sh a100-cu117-vbench-cpu python -m evaluation.hypermotion_xdance.evaluate --prepare-only
tianyi/models/hypermotion/run.sh --requests /workspace/tianyi/models/hypermotion/sample-request.jsonl
scripts/run_a100.sh a100-cu117-vbench python -m evaluation.hypermotion_xdance.evaluate
```

The evaluator downloads the 15 published reference and pose pairs from the pinned [X-Dance dataset](https://huggingface.co/datasets/MCG-NJU/X-Dance). The archived **0.8570444069498326** is a VBench-I2V DINO subject consistency score. It measures reference appearance and consistency between generated frames. [HyperMotion model card](https://huggingface.co/shuolin/HyperMotion)
