"""訓練 PPO 或 SAC 的命令列入口。"""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="以 Train 訓練 PPO 或 SAC，並用 Validation 選模")
    parser.add_argument("--algorithm", choices=("ppo", "sac"), help="演算法，須與 YAML 一致")
    parser.add_argument("--config", type=Path, required=True, help="PPO 或 SAC 設定 YAML")
    parser.add_argument("--dataset", type=Path, required=True, help="PreparedDataset NPZ 路徑")
    parser.add_argument("--seed", type=int, help="覆寫 YAML 的 seed")
    parser.add_argument("--timesteps", type=int, help="覆寫 YAML 的訓練步數")
    parser.add_argument("--output", type=Path, required=True, help="新的訓練輸出目錄")
    parser.add_argument(
        "--environment-config", type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/environment.yaml",
        help="交易環境 YAML，預設為專案的 configs/environment.yaml",
    )
    parser.add_argument("--tensorboard", action="store_true", help="額外寫入 TensorBoard 日誌")
    args = parser.parse_args()

    from pairs_trading.agents.trainer import train_agent

    try:
        manifest = train_agent(
            args.dataset, args.config, args.environment_config, args.output,
            algorithm=args.algorithm, seed=args.seed, total_timesteps=args.timesteps, tensorboard=args.tensorboard,
        )
    except (OSError, ValueError, yaml.YAMLError, BadZipFile) as error:
        parser.error(str(error))
    print(f"訓練完成。模型與訓練資訊見 {manifest}")


if __name__ == "__main__":
    main()
