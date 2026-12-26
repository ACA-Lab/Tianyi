# Helios-Distilled on MetaX C500

[Helios-Distilled](https://huggingface.co/BestWishYsh/Helios-Distilled)
generates a short video from text in three stages. The
[A100 configuration](../../../models/helios_distilled/config.json)
uses BF16 weights, sequential CPU offload, two steps per stage and guidance 4.
The C500 runner uses the PyTorch math backend for attention.

## Inference

Build the [shared C500 image](../README.md#setup) and select a card.
The first run downloads the checkpoint from Hugging Face. The output is a
33-frame video at 448 × 256 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/helios_distilled/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips.
Each seed from 42 to 56 controls both the CPU generator and the device noise
used for upsampling. The final score is the mean of 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model helios_distilled
```
