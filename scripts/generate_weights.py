"""Generate the two fixed-weight tables shipped with the service.

Usage:  python scripts/generate_weights.py [weights_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models import (  # noqa: E402
    DEFAULT_WEIGHTS_DIR,
    WEIGHTS_SEED,
    build_tables,
    save_weights,
    table_sha256,
)


def main() -> None:
    weights_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WEIGHTS_DIR
    draft_path, target_path = save_weights(weights_dir)
    draft, target = build_tables(WEIGHTS_SEED)
    print(f"seed={WEIGHTS_SEED}")
    print(f"draft  -> {draft_path}  shape={draft.shape}  sha256={table_sha256(draft)}")
    print(f"target -> {target_path}  shape={target.shape}  sha256={table_sha256(target)}")


if __name__ == "__main__":
    main()
