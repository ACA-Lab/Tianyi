# SANA-Video 2B 720p on MetaX C500

[SANA-Video](https://huggingface.co/Efficient-Large-Model/SANA-Video_2B_720p_diffusers)
turns a text prompt into a short video. The C500 launcher uses the
[A100 pipeline](../../../models/sana_video_2b_720p/infer.py) with a BF16
transformer, Gemma 2 text encoder and tiled LTX-2 VAE.

## Inference

Follow the [C500 setup](../README.md#setup) to build the shared image and
select one card. The first run fetches the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/sana_video_2b_720p/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

Each clip has 81 frames at 1280 × 704 and 16 fps. The pipeline uses 50
sampling steps, guidance 6 and the [shared negative prompt](../../../models/sana_video_2b_720p/config.json).

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates
15 clips with seeds 42–56 and averages 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model sana_video_2b_720p
```
