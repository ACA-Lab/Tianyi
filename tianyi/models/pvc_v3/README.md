# PVC v3 on A100

[PVC v3](https://huggingface.co/p1atdev/pvc-v3/tree/1222cea362bfa36297519969d9b0fcf88ef1c9f6) generates images of painted PVC figurines. The first run downloads the checkpoint from Hugging Face.

The [Diffusers example](https://huggingface.co/p1atdev/pvc-v3/blob/1222cea362bfa36297519969d9b0fcf88ef1c9f6/README.md) uses 20 steps and guidance 7. Both platforms produce 768 × 768 images with the bundled PNDM scheduler.

## Inference

```sh
bash tianyi/models/pvc_v3/run.sh --prompt 'a blue bird on a branch' --seed 42 --output /outputs/pvc_v3/sample.png
```

## GenEval

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141.
Both platforms draw the initial noise on CPU and use an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate.py --model pvc_v3
```
