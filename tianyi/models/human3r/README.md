# Human3R

Estimate the camera poses of an RGB sequence with Human3R ViT-L/896 on one A100. Pass frames in temporal order. The model uses 512-pixel scene inputs, the recurrent TTT3R update, a reset interval of 100 and seed 42. The output is a NumPy array of camera-to-world matrices. [Model](https://huggingface.co/faneggg/human3r/tree/1902f6b702547870994f15413ed4c61b19dca6b6) · [Author code](https://github.com/fanegg/Human3R/tree/402f2b2c7f20514e99cb42e4126c46b4ff75593f)

```sh
bash tianyi/models/human3r/run.sh --frames /outputs/frame1.png /outputs/frame2.png --output /outputs/poses.npy
python3 evaluation/tum_walking/evaluate.py --model human3r
```

The 16-frame TUM walking_xyz evaluation recorded a similarity-aligned absolute trajectory RMSE of **0.007202880048736369 m**. [Evaluation](../../../evaluation/tum_walking/README.md)
