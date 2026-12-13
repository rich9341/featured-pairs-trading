"""準備配對交易資料的命令列入口。"""

import argparse
import csv
from pathlib import Path

import yaml

from pairs_trading.data.preprocessing import prepare_from_config, save_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="準備配對交易資料")
    parser.add_argument("--config", type=Path, required=True, help="資料設定 YAML")
    parser.add_argument("--output", type=Path, required=True, help="新的 .npz 輸出路徑")
    args = parser.parse_args()
    try:
        dataset, _ = prepare_from_config(args.config)
        save_dataset(dataset, args.output)
    except FileExistsError:
        parser.error(f"輸出檔已存在：{args.output}，請指定新路徑")
    except (OSError, ValueError, csv.Error, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"已輸出 {len(dataset.dates)} 筆資料至 {args.output}")


if __name__ == "__main__":
    main()
