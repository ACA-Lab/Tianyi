# Video-As-Prompt CogVideoX-5B

The model transfers motion from an example video to an input image using the publisher’s MOT pipeline. This run pairs each input with the same author-provided clip, `object-725.mp4`, and its original motion description. The launcher downloads the fixed reference and checkpoint. [Checkpoint](https://huggingface.co/ByteDance/Video-As-Prompt-CogVideoX-5B/tree/437f6f90d2d506e32a62389e7dbcd3d02b9de5e5) · [Reference clip](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/assets/videos/demo/object-725.mp4)

It uses a BF16 CogVideoX MOT transformer and VAE with model CPU offload. Dynamic guidance starts from the native scale of 6. Each output is 720 × 480. The native pipeline runs 50 steps and writes 49 frames at 16 fps on one A100. [Inference settings](config.json) · [Publisher’s inference code](https://github.com/bytedance/Video-As-Prompt/blob/0f30aedfc09c698d9b2ffc0d70d608a7f22d8403/infer/cog_vap.py)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/video_as_prompt_cogvideox_5b/run.sh --prompt 'a brown bear in the water with a fish in its mouth' --image /workspace/tianyi/models/video_as_prompt_cogvideox_5b/bear.jpg --seed 42 --output /outputs/video_as_prompt_cogvideox_5b/bear.mp4
```

The archived A100 run produced 15 decodable videos from 15 VBench input images. The mean over the ten VBench I2V dimensions was **0.8400728425**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model video_as_prompt_cogvideox_5b
```
