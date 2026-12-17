# Motion Consistency Model on MLU590

[Motion Consistency Model](https://huggingface.co/yhzhai/mcm/tree/bdd0be7b07c5e6a1e0b8ca3995ea5de2691fd1d6) speeds up text-to-video generation with a LoRA trained for four-step sampling. The pipeline merges the ModelScope LAION adapter into [ModelScope 1.7B](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b/tree/8227dddca75a8561bf858d604cc5dae52b954d01) and generates 16 frames at 256 × 256 and 7 fps.

## Inference

The first run downloads both checkpoints from Hugging Face. The [A100 settings](../../../models/motion_consistency_model/config.json) select FP16 weights, LCM timestep scaling 4.0 and guidance 1.0. A CPU generator supplies the noise. The MLU runs the text encoder, denoiser and VAE in turn.

```sh
bash tianyi/platforms/MLU_590/motion_consistency_model/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/motion_consistency_model/swimmer.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model motion_consistency_model
```

[VBench](../../../../evaluation/vbench_t2v) generates 15 clips with seeds 42–56 and reports the mean of 16 scores. Results go to `outputs/motion_consistency_model/vbench-t2v15-mlu590/`.
