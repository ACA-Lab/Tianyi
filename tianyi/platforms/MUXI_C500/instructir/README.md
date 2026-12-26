# InstructIR on MetaX C500

InstructIR restores images using text instructions for tasks such as
denoising or deblurring. C500 runs the same FP32 restoration network and
instruction head as A100. The BGE text encoder runs on CPU, and the image
stays at its original resolution.
[InstructIR weights](https://huggingface.co/marcosv/InstructIR/tree/faa7dcfaa04721d7e0e52d4dbef2abb5f5b5d07a) ·
[BGE text encoder](https://huggingface.co/TaylorAI/bge-micro-v2/tree/3edf6d7de0faa426b09780416fe61009f26ae589)

## Inference

Build the shared image and select a card using the [C500 setup](../whitebox_cartoonizer/README.md).

Example input · [bench-noisy.png](../../../models/instructir/bench-noisy.png)

```sh
bash tianyi/platforms/MUXI_C500/instructir/run.sh \
  --image /workspace/tianyi/models/instructir/bench-noisy.png \
  --prompt 'Remove the noise and keep the details of the bench.' \
  --seed 42 --output /outputs/restored.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model instructir
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) grades 50
restorations against the source images and instructions. The normalized
Judge score was **0.418** on C500 and **0.434** on A100.
