# AlayaWorld on MLU590

[AlayaWorld](https://github.com/AlayaLab/AlayaWorld) turns an image and a text prompt into a video along a camera path. This example uses the author's case 1 path and splits the sequence across four MLU590 cards. Four denoising steps produce 32 frames at 448 × 256 and 24 fps.

## Inference

Set `HF_TOKEN` for a Hugging Face account with [Gemma access](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized). The first run downloads Gemma, [AlayaWorld](https://huggingface.co/AlayaLab/AlayaWorld) and [Depth Anything 3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1).

The CPU projects the reference frames and resolves depth ties. Denoising runs on the four MLU590 cards.

The initial noise uses the shared A100 sine and cosine tables. If the cache is empty, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME`.

Example input · [input.jpg](../../../models/alayaworld/input.jpg)

```bash
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/alayaworld/run.sh \
  --image /workspace/tianyi/models/alayaworld/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/boat.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model alayaworld
```

The evaluator generates 15 clips with seeds 42–56, then runs the ten VBench-I2V metrics on CPU. It uses the same camera path for every clip.
