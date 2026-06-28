"""Invert filename-to-number mappings for image lookup during augmentation.

`filename_to_number.json` is convenient for tagging features with ids, while
`number_to_filename.json` is needed when the generator picks a hash id and must
recover the source image path.
"""

from __future__ import annotations

import argparse

try:
    from .common import dump_json, load_json
except ImportError:
    from common import dump_json, load_json


def invert_mapping(filename_to_number: dict[str, int]) -> dict[str, str]:
    """Convert integer ids to JSON string keys for stable lookup."""
    return {str(number): filename for filename, number in filename_to_number.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Invert filename_to_number.json into number_to_filename.json."
    )
    parser.add_argument(
        "--input",
        default="filename_to_number.json",
        help="Input filename-to-number JSON path.",
    )
    parser.add_argument(
        "--output",
        default="number_to_filename.json",
        help="Output number-to-filename JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filename_to_number = load_json(args.input)
    number_to_filename = invert_mapping(filename_to_number)
    dump_json(number_to_filename, args.output)
    print(f"Saved {len(number_to_filename)} entries to {args.output}")


if __name__ == "__main__":
    main()
