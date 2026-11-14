# ViViT 重現缺檔查證

查證時間（UTC）：2026-11-14T21:28:52.430855+00:00

本包是目前可讀工作站檔案的補充證據集合；未執行模型、未重新產生樣本、未修改來源檔案。原始檔以移除開頭 `/` 的絕對路徑保存，例如 `user/undergraduate/rjchen25/scenic-vivit/...`，保留相對結構並避免不同來源撞名。`evidence/` 與本報告是本次產生的查證文件，不是歷史實驗輸出。

## 1. 原始 logits／encoder 輸入匯出腳本

**未找到可確認的專用匯出腳本。** 優先來源 scenic-vivit、dmvr 搜尋 ViViT_Output、encoder_block_in、layer_norm_input、savetxt、np.save、capture_intermediates、sow；另在較廣文字範圍搜尋前三項識別字、checkpoint 名稱、實驗目錄名稱與 ViViT（不分大小寫）。相關命中保存在 `evidence/priority_keyword_hits.txt` 和 `extended_relevant_hits.txt`。

- `scenic/projects/vivit/run_inference_batch_v3.py:255-285,337-345,479-480`：prepare_batch 建立模型輸入，apply 回傳 logits，之後 softmax 並只存 prediction CSV。未見原始 logits 或內部 encoder 輸入序列化。
- `run_inference_batch_v2.py:218` 計算 logits，未見要求的匯出。
- Scenic 其他模型／transfer trainer 的 capture_intermediates 和其他套件的 np.save 是泛用工具或其他模型用途，不能證明曾匯出 ViViT 指定 tensor。SimCLR README 的 Table 1 及 /tmp/cross_platform_table1_only.txt（Qwen3 比較）也不是本次要找的 ViViT Table 1，因此未打包。

## 2. 同 sample ID 樣本、shape、排列與檔名

**未找到歷史原始 logits／encoder 輸入配對**，因此 sample ID、實測 shape、序列化軸順序與原始檔名規則均未知；詳見 `evidence/sample_manifest.json`。沒有新生成或以其他資料冒充的 tensor。

程式碼可推得的規格（僅供定位，非歷史樣本實測）：v3 預設模型輸入 `[1,32,224,224,3]`，軸為 batch/time/height/width/RGB；400 類 head 預期 logits `[1,400]`。SpaceTimeViViT 在 model.py:590-644 把 tubelet 特徵整理成 batch/time/spatial_tokens/channels，SpatialTransformer 透過 jax.vmap(in_axes=1) 執行；所以不能在未知道擷取 hook 的情況下，把內部擷取結果指定成某個確定的 time/batch 排列。第一層 spatial encoder 每個時間切片含 197 個 token（196 patch+CLS）、768 channels；temporal encoder 含 17 個 token（16 tubelet+CLS）、768 channels。模型輸入 batch、encoderblock 輸入與 LayerNorm 輸入是不同位置，不能互換。

## 3. checkpoint 現存位置、來源與訓練設定

**未找到 checkpoint_114001／checkpoint_mhl 實體**。所有指定及 /user 對應候選位置，連同 null 大小／SHA-256，記於 checkpoint_locations.json。無檔可讀就不能計算雜湊；沒有把原始碼或 git commit 的 hash 當作 checkpoint hash。ZIP 不含 checkpoint。

已確認的歷史路徑：

- `record/train_0309_1.log:478-480`：新 workdir train/train_0309_1 尚無 checkpoint，接著從 `/user/undergraduate/rjchen25/share/checkpoint_114001` 還原，之後從 step 1 重新開始訓練並保存 checkpoint_5001 等。這證明當時讀過該路徑，不證明它的最初來源或與其他同名 checkpoint 位元一致。
- `scenic/projects/vivit/inf_log/inf_0309_2.log:17-19`：從 `/users/undergraduate/rjchen25/scenic-vivit/train/train_0301_5/checkpoint_114001` 成功讀出 params/model_state 等。此 log 只到推論開始，沒有最終 accuracy。
- `run_inference_batch_v2.py:120`：引用 `/users/undergraduate/rjchen25/share/checkpoint_mhl`，但未找到其實體或足以證明成功載入的紀錄。v2:149 使用 opt_state/0/trace 作為 params，不能把這個舊實驗寫法當成已驗證的權重來源。

已收集目前的 Kinetics-400 configs（含 my_config.py）、main.py、trainers.py、ricky_trainer.py／v2 及訓練 logs。my_config.py 定義 hidden_size=768、spatial/temporal 各12層12 heads、AdamW、80 epochs 等，但它目前指向的 pretrain_checkpoint 路徑與 train_0309_1.log 不同，且沒有證據它就是產生 checkpoint_114001 的精確 config。scenic/main.py:73,76 另引用 `train/train_0317_2/QAT_config_0317_2.py` 和 `train/train_0312_1/my_config_0312.py`；這兩份 config 及 train_0301_5 原始設定皆缺。

`environment.yml` 為 vivit_4 / Python3.12.12 / JAX0.9.0.1 / Flax0.12.3；train_0309_1.log traceback 也確實記錄過 vivit_4/lib/python3.12/site-packages 路徑。這是環境曾使用的歷史證據，現存只有 envs/vivit，沒有聲稱現在 vivit_4 可執行。沒有打包 Conda 環境。

README 中官方 checkpoint 連結只作參考，**不是已證實的實際來源**。下載命令、原始 URL、檔案校驗碼及完整訓練來源鏈仍缺。

## 4. Table 1 的 FP32 / Static INT8 / Dynamic INT8

**未找到足以對應該 Table 1 三列的完整評估流程。** 找到一份高度吻合的 Table 1 文稿：`/user/undergraduate/wfching25/HIP_Fusion/paper/concise_report_20260928/asp_reference.txt`，題為 A Quantization-Aware Frame-Pipelined FPGA Accelerator for Video Transformers，作者含 Min-Hua Luo、Ruei-Jhuo Chen。已將完整原始文字連同原版權／使用聲明保留（這份論文不是 Apache 原始碼，不賦予新的授權；首頁仍有 DOI/ISBN placeholder，應視為本地文稿證據）。第211-218行表格列出：

| 實作 | GEMM 精度 | activation scale | GELU | Top-1 |
|---|---|---|---|---|
| FP32 | FP32 | — | Exact | 71.33% |
| Static INT8 | INT8 | Fixed | Exact | 68.72% |
| Dynamic INT8 (SW) | INT8 | Per-token | Exact | 71.19% |
| Dynamic INT8 (FPGA) | INT8 | Per-token | Tanh Approx. | 70.19% |

文稿第258-265行說明 Static 為 offline-calibrated、Dynamic 為 runtime token-wise；這只是文稿宣稱，仍未找到支撐這些數字的評估腳本、校正設定或 exact GELU 實驗 logs。沒有把論文表格當成執行紀錄，也未斷言它一定是使用者手上的同一版 Table 1。

找到並收集的近似相關證據：

## 搜尋範圍與限制

優先實地檢查 `/user/undergraduate/rjchen25`、`/user/undergraduate/mhluo25`；`/users` 在目前檔案系統不存在。對 `/user`、`/home`、`/workspace`、`/media`、`/mnt`、`/path`、`/tmp` 做檔名盤點，共 543125 條可列舉檔案路徑；排除環境／快取等目錄，詳 search_scope.json。在擴大範圍的 82356 份小於等於12 MiB的程式／設定／文字檔中執行內容搜尋（逐檔最多25個命中）。優先 Scenic 原始碼另以要求的完整關鍵字搜尋。Git HEAD 樹及 all refs 路徑歷史亦檢查指定檔名，未找到對應歷史 tensor 或匯出檔路徑。

/media/root、/media/tschen25 及部分使用者隱藏資料夾權限不足；rjchen25/.bash_history 先前及本次未能讀取；沒有繞過權限或掛載其他磁碟。未搜尋遠端主機、未下載網路資料、未掃描無關大型二進位或壓縮包內容，不能把「本次未找到」解釋成「任何地方都不存在」。詳細可讀性錯誤摘錄於 priority_access_errors.txt。

## 原始碼來源、完整性與授權

Origin: https://github.com/rickyC3/scenic-vivit.git
Branch: main
Commit: 8b3507090b52c182d5928103b7941415a8d5d8c8

本包採現存 working tree，不是假定乾淨 HEAD；source_git_status.txt 與 source_local_changes.patch 保留目前狀態及 git diff HEAD --binary（包括已追蹤 bytecode 差異；不包含未追蹤檔內容）。來源路徑、大小、原始 mtime 與 SHA-256 見 source_manifest.json。原有 LICENSE、simclr/LICENSE、論文原有 ACM copyright/permission 文字與每份原始碼 copyright/license headers 均保留；未替來源檔案新增或變更授權。

只打包不超過12 MiB的相關程式、設定、歷史 logs 與結果 CSV；沒有完整資料集、模型權重、Conda 環境或新產生的模型樣本。SHA256SUMS.txt 校驗包內全部其他項目。
