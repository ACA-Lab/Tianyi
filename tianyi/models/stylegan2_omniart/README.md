# StyleGAN2 OmniArt

```bash
bash tianyi/models/stylegan2_omniart/run.sh --output-dir /outputs/stylegan2_omniart
```

The launcher uses NVIDIA's StyleGAN2 generator from the StyleGAN3 repository.
It samples CPU Gaussian latents and renders on CUDA with constant synthesis
noise. [Checkpoint](https://huggingface.co/ludusc/stylegan2-omniart/tree/12825670f95c243abea4b5927d89389383631303)
[Generator source and license](https://github.com/NVlabs/stylegan3/tree/c233a919a6faee6e36a316ddd4eddababad1adf9)
