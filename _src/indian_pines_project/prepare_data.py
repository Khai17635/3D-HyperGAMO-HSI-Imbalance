from __future__ import annotations

import argparse
import json
from pathlib import Path

from gan_kltn.data import prepare_indian_pines


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị Indian Pines theo giao thức B của luận văn")
    parser.add_argument("--data-dir", required=True, help="Thư mục chứa ba file .mat")
    parser.add_argument("--output", default="data/indian_pines_protocol_b.npz")
    parser.add_argument("--preprocessor", default="data/preprocessor.joblib")
    parser.add_argument("--components", type=int, default=40)
    parser.add_argument("--patch-size", type=int, default=11)
    args = parser.parse_args()

    prepared = prepare_indian_pines(
        args.data_dir,
        n_components=args.components,
        patch_size=args.patch_size,
        preprocessor_path=args.preprocessor,
    )
    prepared.save(args.output)
    print(json.dumps(prepared.metadata, ensure_ascii=False, indent=2))
    print(f"Đã lưu dữ liệu: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

