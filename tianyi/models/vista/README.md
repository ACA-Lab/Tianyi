# Vista

[Vista](https://github.com/OpenDriveLab/Vista) predicts future driving frames from a starting image. This entry point uses one A100 with CUDA 12.4 and the authors' released Vista weights. It downloads Vista and its OpenCLIP image encoder from Hugging Face.

Example input · [road.jpg](road.jpg)

The road input is rendered for the example.

```bash
tianyi/models/vista/run.sh \
  --image /workspace/tianyi/models/vista/road.jpg --seed 42 --output-dir /outputs/vista

python -m evaluation.vkitti2_future.evaluate
```

The evaluation reads 25 frames from each of 15 fixed Camera_0 sequences in the official [Virtual KITTI 2 RGB archive](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/). It supplies frame 0 to Vista, evaluates frames 1–24 against the reference, and averages PSNR and SSIM equally by sequence. The archived run scored 14.6471019632 dB PSNR and 0.4669872622 SSIM on this 360-frame proxy. The dataset is provided by Naver Corporation under CC BY-NC-SA 3.0.
