from safetensors.torch import load_file
from spandrel.architectures.DAT import DAT

from tianyi.models.nomos8k_dat_x4.infer import download_model
from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.spandrel_sr import upscale


def load_model():
    use_fp32()
    net = DAT(
        upscale=4,
        img_size=64,
        in_chans=3,
        img_range=1.0,
        split_size=[8, 32],
        depth=[6] * 6,
        embed_dim=180,
        num_heads=[6] * 6,
        expansion_factor=4,
        resi_connection="1conv",
    )
    net.load_state_dict(load_file(download_model()))
    return net.eval().to("npu:0")


if __name__ == "__main__":
    main(load_model, upscale)
