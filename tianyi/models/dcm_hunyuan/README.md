# DCM Hunyuan

The A100 run used sequential CPU offload and four DCM denoising steps to generate 29 frames at 1280 × 720 and 24 fps. Weights download from Hugging Face on first use. [Checkpoint](https://huggingface.co/cszy98/DCM/tree/91f83b8c25fa152a7467ca8ad840995742a327e7/DCM_HY) · [Author code](https://github.com/Vchitect/DCM) · [Sampling configuration](config.json)

```bash
bash tianyi/models/dcm_hunyuan/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/dcm.mp4
python3 evaluation/vbench_t2v/evaluate.py --model dcm_hunyuan
```

The archived 15-video VBench score is **0.673882**, the mean of 16 dimensions.
