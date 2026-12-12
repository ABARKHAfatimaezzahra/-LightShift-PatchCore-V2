"""Command line entry point for creating missing category-specific B1 banks."""

from __future__ import annotations

import argparse

from src.b1_memory_bank import build_category_b1_bank
from src.config import CATEGORIES, ARTIFACTS_DIR
from src.patchcore import load_feature_extractor


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--category", choices=(*CATEGORIES, "all"), default="all",
        help="Category to build, or all supported categories (default).",
    )
    args = parser.parse_args(argv)
    categories = CATEGORIES if args.category == "all" else [args.category]

    missing = [
        category for category in categories
        if not (ARTIFACTS_DIR / f"{category}_memory_bank_b1.pt").exists()
    ]
    extractor = load_feature_extractor() if missing else None
    for category in categories:
        result = build_category_b1_bank(
            category, feature_extractor=extractor, artifacts_dir=ARTIFACTS_DIR
        )
        action = "created" if result.created else "already present; preserved"
        print(
            f"{category}: {action}; reference_images={result.reference_images}; "
            f"patches_before_coreset={result.full_patch_count}; "
            f"patches_after_coreset={result.coreset_patch_count}; "
            f"shape={tuple(result.bank.shape)}; dtype={result.bank.dtype}; "
            f"path={result.path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
