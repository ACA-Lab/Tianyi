"""Restore video detail with LTX-2.3 ICEdit Insight on MetaX C500."""

from tianyi.models.ltx23_iced_insight.infer import main

if __name__ == "__main__":
    main(ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg", work_dir="/outputs")
