"""Score OmniAvatar on 15 short LibriSpeech clips with SyncNet on MLU590."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.wan_s2v_syncnet.evaluate_MLU590 import evaluate

    evaluate(
        "omniavatar_14b",
        __doc__,
        fixtures="evaluation/omniavatar_syncnet/fixtures.json",
        muxed_audio=True,
        scorer="--omniavatar-score",
    )
