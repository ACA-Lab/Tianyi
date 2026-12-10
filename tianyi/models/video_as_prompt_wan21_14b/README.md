# Video-As-Prompt Wan2.1-14B

The model transfers motion from an example video to an input image using the publisher’s MOT pipeline. This run pairs each input with the same author-provided clip, `man-534.mp4`, and its original motion description. The launcher downloads the fixed reference and checkpoint. [Checkpoint](https://huggingface.co/ByteDance/Video-As-Prompt-Wan2.1-14B/tree/f0d6ab4750283dc87befcb8d69f2c487c53305df) · [Reference clip](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/man-534.mp4)

It streams one BF16 transformer block at a time, offloads the text and image encoders and VAE to CPU, and keeps the CLIP vision encoder and VAE in FP32. Guidance is 5. Each output is 832 × 480. The native pipeline runs 50 steps and writes 49 frames at 16 fps on one A100. [Inference settings](config.json) · [Publisher’s inference code](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/infer/wan_vap.py)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/video_as_prompt_wan21_14b/run.sh --prompt 'a brown bear in the water with a fish in its mouth' --image /workspace/tianyi/models/video_as_prompt_wan21_14b/bear.jpg --seed 42 --output /outputs/video_as_prompt_wan21_14b/bear.mp4
```

The archived A100 run produced 15 decodable videos from 15 VBench input images. The mean over the ten VBench I2V dimensions was **0.8380687978**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model video_as_prompt_wan21_14b
```
