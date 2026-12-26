# StableAvatar on MetaX C500

[StableAvatar](https://github.com/Francis-Rings/StableAvatar) animates a reference image using speech and a text prompt. The [shared inference pipeline](../../../models/stable_avatar/infer.py) runs 50 steps with sequential CPU offload. The transformer and text encoder use BF16. The VAE, image encoder and Wav2Vec2 use FP32.

## Inference

[Build the shared image](../README.md#setup) from the repository root and select the assigned card. The launcher downloads the [Hugging Face weights](https://huggingface.co/FrancisRing/StableAvatar) on first use.

Example inputs · [portrait.jpg](../../../models/stable_avatar/portrait.jpg) · [sample-speech.wav](../../../models/stable_avatar/sample-speech.wav)

~~~sh
bash tianyi/platforms/MUXI_C500/stable_avatar/run.sh \
  --image /workspace/tianyi/models/stable_avatar/portrait.jpg \
  --audio /workspace/tianyi/models/stable_avatar/sample-speech.wav \
  --prompt 'A person speaking to the camera' \
  --seed 42 --output /outputs/avatar.mp4
~~~

Use `--author-audio` in place of `--audio /workspace/tianyi/models/stable_avatar/sample-speech.wav` to use the [publisher's sample](https://github.com/Francis-Rings/StableAvatar/blob/38625187dc10913ba4facc32341a841ce0a8f29b/examples/case-1/audio.wav).
## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) pairs each of 15 reference images and prompts with the first 3.4 seconds of the sample. Each 512 × 512 video contains 85 frames at 25 fps. The CPU judges score ten visual dimensions.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_avatar
~~~
