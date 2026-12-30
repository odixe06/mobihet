# Bàn giao sống — 03/12/2026 (+07)

Snapshot: [02/12 sáng (chi tiết wave 6–12, code GEN/ablation)](../../archive/handoffs/continue-2026-12-02-dt-main-ablation.md),
[30/11 GEN wave 2](../../archive/handoffs/continue-2026-11-30-gen-wave2.md).

[Thiết kế MobiHet DT](../../../experiment/docs/research/mobihet-dt.md) ·
[Ablation G0/NB/NC](../../../experiment/docs/research/mobihet-ablation.md) ·
[archive trước DT](../../../experiment/docs/archive/mobihet-pre-dt/README.md)

Ưu tiên ablation 5k trước 10k. Model nhỏ lấy account ít quota, model lớn lấy account nhiều quota.

## Job đang chạy

State ở `~/.codex/long-jobs/jobs/<job>/state.json`. Log dưới `runs/gen-full/`.

| Job | Log | Việc |
|---|---|---|
| `mobihet-dt-collect-dec03-current` | `watch-dec03-current.log`, `watch.log` | Pull và audit exact ref |
| `mobihet-dt-full-matrix-dec03` | `finish-matrix-dec03.log` | Cập nhật CSV, nối phiên mới từ checkpoint audit |
| `mobihet-dt-release-resume-dec03` | `release-dt-resume-dec03.log` | Nối backup draft DT 5k, ưu tiên staging đã tải |

Ba ref QUEUED cũ bị bỏ qua theo yêu cầu owner. Ba bản thay thế dưới đây được xác minh RUNNING ngày 03/12.
Notebook giữ nguyên SHA-256.

| Ref cũ | Ô | Ref thay thế |
|---|---|---|
| `minhgia2026/garlic-folly/1` | DAGSNet NC s43 | `emtrangtri/sorrel-belfry/1` |
| `minhgia2026/peach-kame/1` | Mixed case2 NB s43 | `thuyanh316/kingcup-archway/1` |
| `sonlebaodac/yew-oast/1` | Mixed case3 NC s42 | `catbaochau/wagtail-dovecote/1` |

Wave 11 đã gửi đủ 36 ô, wave 12 đã gửi đủ 9 ô FeatureBERT. Hai kernel đã bị hủy trong hàng đợi.
`chuchuotdaubep/lavender-stable/1` đã được thay bằng `dinhan20t/oriole-flintlock/1`, audit PASS R50.
`chuchuotdaubep/cumin-keep/1` là BERT G0 seed 43, đã thay bằng `huygia1611/quartz-larkspur/1` (RUNNING lúc xác minh). Biên nhận `cumin-keep-replacement.json`.

| Phiên cha | Checkpoint | Tài khoản và slug nối được chọn |
|---|---:|---|
| `heykewtiie/damask-grange/1` | R34 |  `chuchuotdaubep/kingfisher-marble/1` (RUNNING, log xác nhận restore R34) |
| `dinhan25/rosemary-pagoda/1` | R33 | `dinhan25/hemlock-mews/1` (RUNNING, log xác nhận restore R33) |
| `hiulhuy/saffronia-minaret/1` | R35 |  `hiulhuy/cobalt-duneland/1` (QUEUED lúc xác minh) |
| `nguyenminhtran060113/summit-bastion/1` | R38 | `chuchuotdaubep/cypress-starling/1` (slot thứ hai, RUNNING) |
| `takids1909/glimmer-cairnfield/1` | R37 | `dinhan20t/pumice-gazelle/1` (relay đã xác minh private, checkpoint qua CRC, QUEUED khi gửi) |

ORICO mất kết nối lúc 08:34 (+07), làm hỏng lượt đóng gói R38 và ngắt tải R37. Mount đã trở lại. Worker kiểm CRC toàn bộ hai shard trước khi đóng gói và tiếp tục các file tải dở. `chuchuotdaubep` còn 19,26 giờ GPU lúc xác minh và một phiên RUNNING. Phiên chéo tài khoản gắn dataset private, kiểm SHA-256 trước khi giải nén và xác minh
checkpoint trước khi train. Chỉ `push-ledger.jsonl` xác nhận ref/version đã được Kaggle nhận. Owner yêu cầu tránh giao kernel mới
cho `sonlebaodac` và `minhgia2026` do tiền sử QUEUED. Collector giữ theo dõi kernel đã có trên hai tài khoản.

Backup DT 5k đã xác minh 9 endpoint R50 và 33 asset checkpoint/manifest. Đã khôi phục mẫu `minhtran0601/saffron-isle/1`.
Worker đang nối `khunglongtrex/ember-coulee/1` sau HTTP 403. Hai phần còn nguyên ở staging, draft chưa có asset của ref này.

FLOP 5k đã chốt **24/24 trace**, gồm FeatureBERT thay thế `huygia1611/cicada-lanternhouse/1`. Retry pull cùng version
đã khôi phục hai trace tải dở. Sáu ZIP và CSV khớp SHA-256 trên draft, tải lại ZIP FeatureBERT và kiểm CRC thành công.
[CSV](../../../experiment/experiments/mobihet-dt-compute-5k.csv). Ledger và biên nhận ở `../experiment/runs/compute-dtabl-kaggle-20261202/`.
Thư mục `local-validation` của batch đã chuyển sang ORICO vì ổ hệ thống đầy. Symlink cũ vẫn truy cập được và SHA-256 từng file đã khớp.

## Kết quả

Đối chiếu collector ngày 03/12 xác nhận **99/108 PASS R50** gồm **27/27 DT** và **72/81 ablation**.
[CSV audit snapshot](../../../experiment/experiments/mobihet-dt-results.csv).

[DT R50 và screening](../research/screening-gen.md) ·
[Compute G0/NB/NC](../../../experiment/docs/research/mobihet-ablation.md) ·
[CSV 10 metric và backup](backup.md#github-release--mobihet-dt-5k).

## Bước tiếp (theo thứ tự)

1. Kiểm biên nhận push phiên nối và phiên thay thế. Collector pull và audit khi terminal, nối tiếp từ checkpoint hợp lệ nếu thiếu R50.
2. Sau audit R50, đối chiếu DT 3 seed và ablation cùng seed, cập nhật [screening-gen](../research/screening-gen.md)
   và [ablation](../../../experiment/docs/research/mobihet-ablation.md). Owner duyệt thêm hàng DT vào bảng chính và thay `MOBIHET_HP`.
3. Kiểm Release đủ 108 ô, SHA-256 và bản khôi phục mẫu. Biên nhận từng ref nằm ở `runs/gen-full/release-receipts/`.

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

- DVC đã gỡ khỏi repo 26/11; kết quả cũ ở ZIP trên Release draft `onedrive-20261230` ([backup](backup.md)). Pull GEN nằm ở `runs/gen-full/pulls/`. DT và ablation đang backup riêng trên GitHub Release.
