from __future__ import annotations

import site
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
SRC = ROOT / "src"

site.addsitedir(str(VENDOR))
site.addsitedir(str(SRC))

from raw_text_review_pipeline.pipeline import main


if __name__ == "__main__":
    main()
