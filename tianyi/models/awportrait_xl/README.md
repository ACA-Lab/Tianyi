# AWPortrait XL v1.1

AWPortrait XL is an SDXL checkpoint fine-tuned for fashion and portrait photography. The pipeline uses the author's DPM++ 2M Karras setup at 768 × 1152, with 30 steps and guidance 3. The single-file checkpoint loads in FP16 and the VAE upcasts to FP32 for decoding. [Published checkpoint and settings](https://huggingface.co/awplanet/AWPortraitXL/tree/48bef88a7bfa7d318747f5194b8296128e864aef)

## Inference

The launcher downloads the checkpoint and SDXL configuration from Hugging Face.

```sh
bash tianyi/models/awportrait_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses 100 prompts and CPU seeds 42–141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model awportrait_xl
```
