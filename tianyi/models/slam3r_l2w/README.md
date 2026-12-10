# SLAM3R Local-to-World

SLAM3R first estimates point maps with its Image-to-Points checkpoint. The Local-to-World checkpoint then registers the second view to the first using the point maps and the image encoder's tokens. Both stages run on one A100. The output contains two point maps and their confidence maps. [Image-to-Points weights](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e) · [Local-to-World weights](https://huggingface.co/siyan824/slam3r_l2w/tree/4abb40ec5fb423d0beb0a2bc0804dfa603123cff) · [Author source](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/slam3r_l2w/run.sh --first /workspace/tianyi/models/slam3r_l2w/kitchen-00.jpg --second /workspace/tianyi/models/slam3r_l2w/kitchen-08.jpg --output /outputs/world.npz
python3 evaluation/seven_scenes_points/evaluate.py --model slam3r_l2w
```

On the 7-Scenes Chess test sequence 03, the two-frame mean Chamfer distance was **0.3887395642743974 m**. The evaluator also reports the earlier training-sequence check on seq-01 separately. Its archived frame distances, 1.4935475401527978 m and 1.6452623042934462 m, average to **1.569404922223122 m**. The historical tracker lists **1.569404262016122 m** for that training check. [Evaluation](../../../evaluation/seven_scenes_points/README.md)
