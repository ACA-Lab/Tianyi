# Video-As-Prompt Wan2.1-14B on MLU590

[Video-As-Prompt](https://github.com/bytedance/Video-As-Prompt) animates a still image using motion from a reference clip. The Wan2.1-14B pipeline uses the same [motion clip, description and sampling settings](../../../models/video_as_prompt_wan21_14b/config.json) as A100.

## Inference

The first run downloads the [weights](https://huggingface.co/ByteDance/Video-As-Prompt-Wan2.1-14B/tree/f0d6ab4750283dc87befcb8d69f2c487c53305df) from Hugging Face and the reference clip from the author's repository.

Example input · [bear.jpg](../../../models/video_as_prompt_wan21_14b/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/video_as_prompt_wan21_14b/run.sh \
  --image /workspace/tianyi/models/video_as_prompt_wan21_14b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/video_as_prompt_wan21_14b/bear.mp4
```

One MLU590 runs the denoiser one transformer block at a time, with weights streamed from host memory. The CPU computes the complex128 rotations and solves the small UniPC systems. The 50-step sampler uses guidance 5 and produces 49 frames at 832 × 480 and 16 fps.

## VBench I2V

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model video_as_prompt_wan21_14b
```

The [evaluator](../../../../evaluation/vbench_i2v) pairs 15 images and prompts with the same motion reference, using seeds 42–56. It averages ten scores. Background consistency and aesthetic quality use CLIP on MLU590. The other eight run on CPU.
