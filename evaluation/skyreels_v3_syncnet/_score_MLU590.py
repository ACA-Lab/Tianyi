"""Score the muxed SkyReels videos with the archived CPU SyncNet route."""

from pathlib import Path

from evaluation.wan_s2v_syncnet._score import main

if __name__ == "__main__":
    main(
        Path("/outputs"),
        fixtures=Path(__file__).with_name("fixtures.json"),
        muxed_audio=True,
        syncnet=Path("/opt/tianyi/hdtf-syncnet"),
        device="cpu",
        require_all_tracks=True,
    )
