# Cinemo on MLU590

[Cinemo](https://github.com/maxin-cn/Cinemo/tree/7cd7f2733025d5bc81320f4b596adfd6dc81268f) animates a still image from a text prompt. It keeps the low frequencies of the input image and mixes them with noise. The video starts with the reconstructed image, followed by 15 generated frames at 512 × 320 and 8 fps.

## Inference

Place the input image in the mounted output directory. The first run downloads the [weights](https://huggingface.co/maxin-cn/Cinemo/tree/88d88711a69f83e6e53a06e522fc3d151103803f) from Hugging Face. The CPU prepares the image and mixes frequencies in double precision. The MLU runs the text encoder, 50 DDIM steps and the temporal VAE in FP16.

```sh
bash tianyi/platforms/MLU_590/cinemo/run.sh --image /outputs/input.jpg --prompt "A bear fishing in a stream" --seed 42 --output /outputs/cinemo/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cinemo
```

[VBench I2V](../../../../evaluation/vbench_i2v) uses the same 15 image and prompt pairs as A100, with guidance 7.5 and motion bucket 8. Videos and scores for the ten dimensions go to `outputs/cinemo/vbench-i2v15-mlu590/`.
