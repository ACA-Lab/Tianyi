# InvSR

InvSR uses a learned noise predictor to restore images at 4× resolution with Stable Diffusion Turbo. The A100 run used a single inversion step at timestep 200, CFG 1, a tiled VAE, patch size 128 and patch batch size eight. Both noise predictor checkpoints use the author's Diffusers implementation. [InvSR source](https://github.com/zsyOAOA/InvSR/tree/609788cd076f1990e38d3912092ca67286e1e0bc) · [Noise predictors](https://huggingface.co/OAOA/InvSR/tree/d14acc02ce3cabf5371aba90389d75f06fe48964) · [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/invsr/run.sh --image /workspace/tianyi/models/invsr/bench-128.png --output /outputs/restored.png --variant v5 --seed 42
python3 evaluation/invsr/evaluate.py --model invsr
```

On 96 Commons portraits the v5 predictor scored **21.459925 dB** mean RGB PSNR. The diftune predictor scored **21.684831 dB** on the same inputs. The original run evaluated both variants on one A100 and used v5 as its primary score. [Evaluation](../../../evaluation/invsr/README.md)
