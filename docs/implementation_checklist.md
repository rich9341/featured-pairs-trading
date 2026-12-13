# Featured V2.0 實作與發布檢查表

| 編號 | 項目 | 驗收依據 |
|---|---|---|
| C-01 | 新版工作樹與資料入口 | 使用公開套件與合成資料獨立執行 |
| C-02 | 交易時間軸 | 使用當期狀態，最後一個價差變動納入 episode |
| C-03 | Reward 與損益 | 手算毛損益、成本與淨損益，驗證 Reward 等於淨損益 |
| C-04 | 價差定義 | 保存 OLS 係數及原始對數價差 |
| C-05 | OLS 資訊邊界 | 改動 Test 行情後，Train 配對與係數保持一致 |
| C-06 | 分割與選模 | 依時間切分，Train 更新、Validation 選模、Test 獨立評估 |
| C-07 | Scaler 資訊邊界 | Train 擬合，Validation/Test 沿用係數 |
| C-08 | 缺失、無效值及暖機 | 資料契約及特徵邊界測試 |
| C-09 | 資料準備與環境邊界 | 環境使用單一已準備 split 與保留的未標準化價差 |
| C-10 | PPO／SAC 訓練 | 兩種代理的小型訓練、保存、載入及推論 |
| C-11 | CLI、設定與路徑 | 四個 `--help`、YAML 相對路徑及跨工作目錄呼叫 |
| C-12 | 統一回測指標 | 手算損益、回撤與換手，對齊三方 Test 路徑 |
| C-13 | 文件與使用範例 | README 的 PowerShell 安裝、完整示範及分段執行 |
| C-14 | GitHub 候選檔案 | 依下列步驟審視追蹤狀態與待發布內容 |
| C-15 | 整合驗收與展示 | 合成行情到三種策略的可重載產物及比較表 |

## 發布前審查

- 在虛擬環境執行 `python -m pip install -e ".[dev]"`、`python -m pytest -q` 與 README 的離線示範。
- 用 `git status -sb` 與 `git diff --stat` 查看候選變更。待發布內容進入暫存區後，以 `git diff --cached --stat` 和 `git diff --cached --name-only` 確認檔案清單。
- 審查候選檔案與公開倉庫的提交資訊，確認授權、個人路徑與敏感資訊符合發布範圍。
- 以 `git check-ignore -v` 核對模型、TensorBoard、生成報表、原始行情與大型歷史產物的排除規則。合成範例與需要公開的少量文件圖片應維持可追蹤。

[README](../README.md) · [架構](architecture.md) · [設計決策](design_decisions.md)
