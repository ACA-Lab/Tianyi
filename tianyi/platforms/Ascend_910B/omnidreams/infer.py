from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.omnidreams.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", ffmpeg=get_ffmpeg_exe())
