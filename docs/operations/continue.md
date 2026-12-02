# Bàn giao sống — 02/12/2026 15:49 (+07)

Snapshot: [02/12 sáng (chi tiết wave 6–12, code GEN/ablation)](../../archive/handoffs/continue-2026-12-02-dt-main-ablation.md),
[30/11 GEN wave 2](../../archive/handoffs/continue-2026-11-30-gen-wave2.md).

[Thiết kế MobiHet DT](../../../experiment/docs/research/mobihet-dt.md) ·
[Ablation G0/NB/NC](../../../experiment/docs/research/mobihet-ablation.md) ·
[Trial trước DT](../../../experiment/docs/trial/README.md)

Ưu tiên ablation 5k trước 10k. Model nhỏ lấy account ít quota, model lớn lấy account nhiều quota.

## Job đang chạy

Codex thread `01a23532-1e05-7b12-ac90-5aa939d1080e`, delivery `queue`. State
`~/.codex/long-jobs/jobs/<job>/state.json`. Theo dõi log bằng `tail -n 200 -F -- <log>`.
Tất cả log bên dưới nằm trong `runs/gen-full/`.

| Job | Supervisor PID | Log | Việc |
|---|---:|---|---|
| `mobihet-dt-collect-20261202` | 7804 | `watch-supervisor.log`, `watch.log` | Query mỗi 20 phút, pull và audit exact ref từ ledger |
| `mobihet-dt-continuations-20261202` | 10633 | `continue-dt.log` | Nối phiên dưới R50 sau audit hai shard và mốc ≥15 phút |
| `mobihet-dt-wave12-gpu-resume-20261202` | 57246 | `dispatch12-gpu-resume.log` | Push 9 ô FeatureBERT theo quota và slot live sau gate CUDA PASS |
| `mobihet-dt-results-20261202` | 11213 | `dt-results.log` | Xuất 10 metric khi đủ R50, báo lại khi audit lỗi cần xử lý |
| `mobihet-dt-release-20261202` | 9830 | `release-dt.log` | Pull output đầy đủ, SHA-256 từng file và asset, restore mẫu, publish khi đủ 108 ô R50 |

Collector và dispatcher cũ đã dừng. Tiếp tục từ `watch-state.json` và `push-ledger.jsonl`.
Wave 11 ghi nhận `sunny070306/ginger-gulch/1` sau khi xác minh lần push cũ không có ref
trên owner cũ. Lúc 12:31, wave 11 có 16/36 receipt. `hunhtnduytn/sepia-lough` lỗi DNS
trước `SaveKernel`; notebook SHA khớp, đọc lại theo owner xác nhận ref chưa truy cập được.
Dispatcher đã nối xong. Wave 11 có đủ **36/36 exact ref** duy nhất, khớp plan và SHA-256 notebook. Collector
tiếp tục pull/audit. Wave 12 đã submit **36/36 ô ngoài FeatureBERT**, khớp plan và SHA-256 notebook. FeatureBERT gate đã PASS. CPU xác minh bit-exact none/DT và KM codec; RTX 3050 xác minh DT/G0/NB/NC R1/R2. Đã submit 1/9 FeatureBERT, còn 8 ô chờ slot/quota. Ledger giữ exact ref. [GitHub Release và biên nhận](backup.md#github-release--mobihet-dt-5k).

## Kết quả

Ảnh chụp 15:49 có 19/27 DT và 35/81 ablation PASS R50. [CSV audit](../../../experiment/experiments/mobihet-dt-results.csv).

[DT R50 và screening](../research/screening-gen.md) ·
[Compute G0/NB/NC](../../../experiment/docs/research/mobihet-ablation.md) ·
[CSV 10 metric và backup](backup.md#github-release--mobihet-dt-5k).

## Bước tiếp (theo thứ tự)

1. Theo dõi receipt chín ô FeatureBERT wave 12 và audit khi kết thúc.
2. Sau audit R50, đối chiếu DT 3 seed và ablation cùng seed, cập nhật [screening-gen](../research/screening-gen.md)
   và [ablation](../../../experiment/docs/research/mobihet-ablation.md). Owner duyệt thêm hàng DT vào bảng chính và thay `MOBIHET_HP`.
3. Kiểm Release đủ 108 ô, SHA-256 và bản khôi phục mẫu. Biên nhận từng ref nằm ở `runs/gen-full/release-receipts/`.
4. FLOP backbone lớn (DAGSNet/BERT/CNN-BiGRU/mixed) đo trên Kaggle T4 cùng harness
   `scripts/compute/build_kaggle_count.py`. Bản 10k DT theo sau ablation 5k.

## Lệnh và đường dẫn

- Batch: `runs/gen-full/` — `plan<N>.json`, `dispatch<N>.py` (wave 9 DT đơn model, 10 DT mixed, 11/12 ablation), ledger chung
  `push-ledger.jsonl`, pulls `pulls/<owner>/<slug>/` (+ `gen-audit.json`), quota `quota-1202.json`, `quota-1202-new.json`.
- Code (experiment): `methods/mobihet_gen.py`, `methods/mobihet_gen_mixed.py`, `methods/mobihet_dtabl.py` (+ `_mixed`),
  `scripts/run_mixed_{gen,dtabl}.py`, builder `--gen`/`--dtabl`/`--slug` ở `build_l4_fl.py`, `build_bert_l4_ablation.py`,
  `build_mixed_l4.py`; audit `scripts/audit_gen.py` (gen, dtabl, mixed). Test `tests/test_mobihet_{gen,gen_mixed,dtabl,dtabl_bert}.py`.
- Báo cáo check theo exact ref xuất bằng `python runs/gen-full/export-dt-results.py <file.csv>`.

## Kaggle

Roster và quota live lấy từ credential host và ledger. `tkayyy` và `trtai0111` dành cho các job khác.
[Quy trình Kaggle](kaggle.md) và [bản ghi backup](backup.md).

## Git / backup

- Git `main` = `ba4f5db`. Working tree có thay đổi chưa commit (phiên trước + docs 01–02/12); repo experiment có code mới 02/12
  chưa commit (mục "Lệnh và đường dẫn"). Chưa được yêu cầu commit.
- DVC đã gỡ khỏi repo 26/11; kết quả cũ ở ZIP OneDrive ([backup](backup.md)). Pull GEN nằm ở `runs/gen-full/pulls/`. DT và ablation đang backup riêng trên GitHub Release.

## Việc tay

- Commit có trailer `Co-Authored-By:` trái quy tắc owner 30/10 (`6bf6e82`, `822406b`, `f01529d`, `ba4f5db` ở mobihet; `803a84f`,
  `288628e` ở experiment). Sửa cần rewrite + force-push `main`: owner quyết.
