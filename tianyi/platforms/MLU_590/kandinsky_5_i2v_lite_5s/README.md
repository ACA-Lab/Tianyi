# Kandinsky 5.0 I2V Lite on MLU590

[Kandinsky 5.0 I2V Lite](https://huggingface.co/kandinskylab/Kandinsky-5.0-I2V-Lite-5s) turns a still image and a prompt into a five-second video. Qwen expands the prompt before the [author's sampler](https://github.com/ai-forever/Kandinsky-5/tree/3a74261b957df0446c1969c5cedf8bbb07969ac2) runs 100 steps with guidance 5 and scheduler scale 10. The output has 121 frames at 24 fps.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and [shared noise tables](../chronoedit_14b/README.md#inference). The first run downloads the DiT, HunyuanVideo VAE, Qwen and CLIP from Hugging Face at the [pinned revisions](../../../models/kandinsky_5_i2v_lite_5s/config.json). The pipeline moves inactive components to CPU between stages.

Place the input image in `outputs/input.jpg`.

```sh
bash tianyi/platforms/MLU_590/kandinsky_5_i2v_lite_5s/run.sh \
    --image /outputs/input.jpg --prompt 'A train crosses a bridge' \
    --seed 42 --output /outputs/kandinsky.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model kandinsky_5_i2v_lite_5s
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) runs three groups of five examples sequentially on one card. Each group starts a fresh process, as the VAE samples the input before the pipeline sets the prompt seed. The ten-dimension mean was 0.828641 on MLU590 and 0.808047 on A100.
