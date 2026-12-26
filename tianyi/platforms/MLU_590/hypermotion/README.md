# HyperMotion on MLU590

[HyperMotion](https://huggingface.co/shuolin/HyperMotion) animates a person in a reference
image using a pose video and a text prompt. The [A100 configuration](../../../models/hypermotion/config.json)
uses 15 FlowMatch Euler steps, guidance 6 and a 480 × 832 frame. The pipeline
drops the reference frame and saves 32 frames at 16 fps.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
From the repository root, put a reference image and a pose clip in `outputs/`.
The launcher downloads the checkpoint and tokenizer from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/hypermotion/run.sh \
    --image /outputs/person.png --control /outputs/pose.mp4 \
    --prompt 'A person waves with one hand.' --seed 42 --output /outputs/wave.mp4
```

The transformer stores weights in FP8 and runs on the MLU in BF16.
The CPU handles the double-precision time and rotary embeddings.

## Evaluation

```sh
python3 evaluation/hypermotion_xdance/evaluate_MLU590.py --model hypermotion
```

The evaluator downloads 15 [X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance)
pairs and uses seeds 42–56. It writes the per-clip DINO subject consistency
scores and their mean to `outputs/hypermotion/xdance-mlu590/scores.json`.
