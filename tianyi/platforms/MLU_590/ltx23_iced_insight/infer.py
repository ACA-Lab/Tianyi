"""Restore compressed video with ICEdit Insight on MLU590."""

from tianyi.models.ltx23_iced_insight.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
