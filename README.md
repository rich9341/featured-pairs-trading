# Featured V2.0

Featured 是配對交易研究專案。從日行情建立價差與市場特徵，使用 Train 訓練 PPO 或 SAC、以 Validation 選擇 checkpoint，再於獨立 Test 上與 Z-score 策略比較。PPO 與 SAC 學習連續目標持倉，Z-score 基準策略以固定進出場門檻提供對照。專案附帶可離線執行的小型合成範例。

## 技術與專案結構

- Python、NumPy、pandas、SciPy、statsmodels 與 scikit-learn 負責資料驗證、時序切分、OLS 及標準化。
- Gymnasium、PyTorch 與 Stable-Baselines3 提供共用交易環境及 PPO／SAC 訓練。設定採 YAML，驗收採 pytest。TensorBoard 為選用項目。

```text
Featured/
├── .gitignore
├── README.md
├── pyproject.toml
├── configs/
│   ├── baseline.yaml
│   ├── data.yaml
│   ├── environment.yaml
│   ├── ppo.yaml
│   └── sac.yaml
├── examples/
│   ├── baseline.yaml
│   ├── ppo.yaml
│   ├── sac.yaml
│   ├── sample_pair.csv
│   └── sample_pair.yaml
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── run_experiment.py
├── src/pairs_trading/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── collector.py
│   │   ├── features.py
│   │   ├── pair_selector.py
│   │   ├── preprocessing.py
│   │   └── schemas.py
│   ├── environment/
│   │   ├── __init__.py
│   │   └── trading_env.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── factory.py
│   │   └── trainer.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── backtester.py
│   │   ├── baseline.py
│   │   ├── metrics.py
│   │   └── reporting.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── runner.py
│   └── utils/
│       └── __init__.py
├── tests/
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_data_pipeline.py
│   ├── test_evaluation.py
│   ├── test_import.py
│   ├── test_pipeline.py
│   ├── test_trading_env.py
│   └── test_trainer.py
├── docs/
│   ├── architecture.md
│   ├── design_decisions.md
│   └── implementation_checklist.md
├── data/                            # 本機資料，Git 忽略
│   ├── raw/legacy/
│   ├── configs/
│   └── processed/                   # 由資料準備流程產生
└── results/                         # 本機實驗輸出，Git 忽略
```

## Windows PowerShell 安裝

使用 Python 3.10 或更新版本。在專案根目錄執行以下指令。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -c "import pairs_trading"
python -m pytest -q
```

若 PowerShell 無法啟用虛擬環境，可用 `.\.venv\Scripts\python.exe` 取代後續指令中的 `python`。在 VS Code 可選用同一個直譯器。

## CLI

```powershell
python scripts/prepare_data.py --help
python scripts/train.py --help
python scripts/evaluate.py --help
python scripts/run_experiment.py --help
```

### 完整離線示範

```powershell
python scripts/run_experiment.py --data-config examples/sample_pair.yaml --ppo-config examples/ppo.yaml --sac-config examples/sac.yaml --environment-config configs/environment.yaml --baseline-config examples/baseline.yaml --algorithm both --seed 0 --timesteps 8 --output results/demo
```

示範讀取 48 日合成行情，依序準備資料、訓練 PPO 與 SAC、在 Validation 選模，再以獨立 Test 回測兩個 checkpoint 及 Z-score Baseline。執行單一代理時，可選 `--algorithm ppo` 或 `--algorithm sac`，只傳入所選代理的設定檔，仍會一併回測基準策略。完整三方比較由 `--algorithm both` 產生。

```text
results/demo/
├── config/                        # 各階段的設定快照
├── prepared/
│   └── dataset.npz
├── models/
│   ├── ppo/
│   └── sac/
├── evaluation/
│   ├── ppo/
│   ├── sac/
│   ├── baseline/
│   └── comparison.csv
└── run_config.json
```

根層 `run_config.json` 記錄各階段狀態、資料及設定來源、seed、步數與產物路徑。各模型目錄包含 Validation 選出的 `best_model.zip`、最後一次更新的 `final_model.zip`、訓練清單、`validation/evaluations.npz` 與 `logs/progress.csv`。各策略的回測目錄包含交易紀錄、指標、累積價差損益與 `evaluation_config.json`，其中的 checkpoint 路徑可追溯至模型目錄。

每次執行須指定新的輸出目錄。若執行途中失敗，保留可供查錯的已產生檔案及階段錯誤紀錄。重跑時請換一個 `--output` 路徑。

### 離線資料準備

```powershell
python scripts/prepare_data.py --config examples/sample_pair.yaml --output data/processed/sample_pair.npz
```

範例 CSV 是 48 日的合成價格，股票代號只用於示範。成功後會得到 44 筆、20 欄的標準化特徵，以及相同日期的未標準化價差、切分標籤與擬合資訊。輸出須指定新的 `.npz` 路徑。從其他工作目錄執行時，可使用腳本與設定檔的絕對路徑。

一般 CSV 的必要欄位為 `date,symbol,open,high,low,close,volume`，日期格式為 `YYYY-MM-DD`。設定檔內的來源相對路徑以 YAML 所在目錄為基準，命令列的輸出相對路徑以目前工作目錄為基準。舊 combined CSV 可設 `source.type: legacy_csv`。如要從 Yahoo 下載每日行情，設定 `source.type: yahoo` 與 `source.range`（例如 `1y`），此來源需要連線。

### 自備行情與發布範圍

公開版本隨附合成 CSV 與範例設定。真實行情、已訓練的模型權重、本機資料設定與完整實驗結果均由使用者本機保存。若要使用自己的行情，請將有權使用的 CSV 放入受 Git 忽略的 `data/raw/`。參考 `configs/data.yaml` 在 `data/configs/` 建立資料設定，更新兩個商品代號及相對於該 YAML 的 `source.path`，再傳給 `prepare_data.py --config` 或 `run_experiment.py --data-config`。

先前的真實行情短跑主要用來驗證資料準備、訓練、選模及回測流程。報表中的對數價差損益無法直接換算為實際帳戶投資報酬率。

### 使用共用環境訓練

```powershell
python scripts/train.py --algorithm ppo --config examples/ppo.yaml --dataset data/processed/sample_pair.npz --seed 0 --timesteps 8 --output results/sample-ppo
python scripts/train.py --algorithm sac --config examples/sac.yaml --dataset data/processed/sample_pair.npz --seed 0 --timesteps 8 --output results/sample-sac
```

這兩個範例僅供確認流程。較長訓練的設定範本位於 `configs/ppo.yaml` 與 `configs/sac.yaml`。預設環境設定為 `configs/environment.yaml`，可用 `--environment-config` 指定另一份。演算法依 YAML 決定，也可用 `--algorithm` 明確指定相同演算法。`--seed` 與 `--timesteps` 可覆寫 YAML。PPO 按完整 rollout 收集資料，實際步數可能大於指定值。SAC 的步數須大於 `learning_starts`。

每次執行須使用新的輸出目錄。PPO 與 SAC 都只使用 Train 更新模型，並用 Validation 的平均 episode Reward 選出 `best_model.zip`。`final_model.zip` 為完成最後一次更新的 checkpoint。最後也會評估一次，因此兩個檔案可能是同一組權重。Test 只隨 NPZ 載入作格式驗證，留待獨立回測。

輸出另有 `run_config.json`、`validation/evaluations.npz` 與 `logs/progress.csv`。需記錄 TensorBoard 時，先執行 `python -m pip install -e ".[tensorboard]"`，再為訓練指令加上 `--tensorboard`，以 `tensorboard --logdir results` 查看。

### Test 回測與比較

```powershell
python scripts/evaluate.py --algorithm ppo --dataset data/processed/sample_pair.npz --model results/sample-ppo --output results/eval-ppo
python scripts/evaluate.py --algorithm sac --dataset data/processed/sample_pair.npz --model results/sample-sac --output results/eval-sac
python scripts/evaluate.py --algorithm baseline --dataset data/processed/sample_pair.npz --baseline-config examples/baseline.yaml --output results/eval-baseline
python scripts/evaluate.py --algorithm compare --dataset data/processed/sample_pair.npz --ppo-model results/sample-ppo --sac-model results/sample-sac --baseline-config examples/baseline.yaml --output results/eval-comparison
```

指定訓練目錄時，會讀取其中的 `best_model.zip`。也可明確指定受信任的 checkpoint ZIP。比較時兩個模型須採相同 checkpoint 政策，預設均用最佳模型。用 `--environment-config` 指定成本與最大持倉。一般資料的基準策略預設使用 `configs/baseline.yaml` 的 `z40`，合成範例用 `examples/baseline.yaml` 的 `z5`。

每次回測須指定新輸出目錄。單次回測會輸出 `trades.csv`、`metrics.csv`、`cumulative_pnl.csv`、`evaluation_config.json`。比較模式為每個策略建立子目錄，另外在根目錄寫入 `comparison.csv`。損益及回撤以對數價差單位呈現，Sharpe-like 為未年化的逐步淨損益比值。

## 測試

```powershell
python -m pytest -q
```

測試涵蓋資料防洩漏、交易時序與成本、模型儲存與載入、回測對齊，以及合成資料的端到端執行。

## 已知限制與擴充方向

- 交易環境根據當期收盤資訊決策，並在同一時點建立模擬部位。若要估計實際投資組合報酬，還須定義可成交時點、雙腿部位、資金、融券與滑價。
- Test 回測走一段固定歷史路徑。多次回放仍屬同一個市場樣本。可以擴充為多配對與 walk-forward 驗證。
- 合成資料只供驗證程式流程。新版使用的資料契約、選模與指標均記錄在設計文件中，舊版研究績效未在新版重現。

詳細資料流、決策及驗收項目可在文件中查閱。[架構](docs/architecture.md) · [設計決策](docs/design_decisions.md) · [實作與發布檢查表](docs/implementation_checklist.md)
