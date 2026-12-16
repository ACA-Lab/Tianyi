# FlexiAct on MetaX C500

[FlexiAct](https://github.com/shiyi-zh0408/FlexiAct) applies the learned `rotate` motion to a still image. The [shared configuration](../../../models/flexiact/config.json) uses [CogVideoX-5B-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V) with the [RefAdapter and rotate weights](https://huggingface.co/shiyi0408/FlexiAct). The sampler runs 20 steps in BF16 with guidance 6 and RefAdapter weight 0.7.

C500 enables antialiasing when resizing the input. It computes masked attention in FP32 blocks of 256 queries and returns BF16 activations.

## Inference

Build the image from the repository root and select the assigned card. Put a source image in `outputs/source.jpg`. The launcher downloads the weights on first use.

~~~sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/flexiact/run.sh \
  --image /outputs/source.jpg --prompt 'A red toy car on a table' \
  --seed 42 --output /outputs/rotate.mp4
~~~

The 720 × 480 video has 49 frames at 8 fps.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same rotate motion for all 15 image and prompt pairs. The CPU judges report the mean of ten dimension scores.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model flexiact
~~~
