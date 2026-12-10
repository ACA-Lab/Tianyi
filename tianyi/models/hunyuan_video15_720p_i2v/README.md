# HunyuanVideo 1.5 720p I2V

The A100 run used Tencent's native BF16 checkpoint with group offload on one GPU. The native transformer converts to the four published Diffusers shards for M000872. The archived run used 50 denoising steps and produced 121 frames at 960 × 960 and 24 fps for the square VBench inputs. [Author code and license](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/tree/60783e704160023913bee78f0b47036d393d4dfa) · [Diffusers release](https://huggingface.co/hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v/tree/dcf088ef4e420dd54bc25930ee810bb6613dfcb5) · [Weight sources and sampling](config.json)

Example input · [input.jpg](input.jpg)

```bash
bash tianyi/models/hunyuan_video15_720p_i2v/run.sh --image /workspace/tianyi/models/hunyuan_video15_720p_i2v/input.jpg --prompt "A brown bear in the water with a fish in its mouth."
python3 evaluation/vbench_i2v/evaluate.py --model hunyuan_video15_720p_i2v
```

The archived 15-video VBench-I2V score is **0.829877**.
