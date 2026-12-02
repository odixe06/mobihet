> Snapshot 01/12/2026 09:10 của bàn giao 30/11 (GEN wave 2 đang push). Không phải trạng thái sống — xem [continue](../../docs/operations/continue.md).

# Bàn giao sống — 30/11/2026 21:30 +07 (máy tắt; không job local nào chạy)

Snapshot trước compact: [archive/handoffs/continue-2026-11-24-before-compact.md](continue-2026-11-24-before-compact.md)
(study LA, lịch sử L4 r50 20/11).

## GEN — bộ sinh synthetic rẻ hơn (30/11/2026, phiên dừng ≈ 21:30 vì owner tắt máy)

**Đọc file này là đủ để tiếp tục.** Chi tiết: [screening-gen](../../docs/research/screening-gen.md) (luật khóa, compute, sim, wave 1).

### Mục tiêu và quyết định owner (30/11)

- MobiHet = L4 bỏ LA (hp `MOBIHET_HP`, repo `~/project/experiment`). Owner gọi tạm "L5". Mục tiêu: **giảm compute của quy trình sinh
  synthetic**, performance tăng hoặc chênh ít, **không tụt ranking** ở repo experiment 5k; phải ổn trên model nhỏ (TabM/SAE/MLP),
  kiểm thêm DAGSNet. Seed 42 trước.
- Ranking: hạng MobiHet hiện tại = vị trí TB 3 seed trong 15 phương pháp FL (DAGSNet #2, TabM #4, SAE #6, MLP #3). Arm s42 so với
  TB 3 seed của 14 phương pháp khác, **không thay hàng nào**. Hạng giữ hoặc lên = nhận. Cách phương pháp ngay trên/dưới **< .001**
  ⇒ chạy thêm seed 43 (xét TB s42/s43, giả định đã báo owner). Không ghi hàng mới vào `experiments/` khi chưa có owner duyệt.
- Pool chung mọi xe nhưng compute tính như mỗi xe tự sinh (K lần). Arm lớp (H1/H2) tách từng kỹ thuật.
- Kaggle: tên kernel phải khác nhau nhiều (kể cả khác seed); guard push 10 phút/account và 1 phút giữa mọi push.
  Account thứ 2 trên một account chỉ push sau khi kernel đầu RUNNING. Model nhỏ chạy sim r50.

### Cơ chế, code, compute

- Phát hiện: `_km_synth` không phụ thuộc xe nhưng sinh lại mỗi step grouped cho cả `Gfix` xe (padding, xe hết step) ở liều 64
  rồi mới cắt. Panel 200: 5,61 M dòng sinh/round, chỉ 0,52 M được train. Chi phí 13.013 FLOP/dòng, cố định theo backbone.
- Code (repo experiment, chưa commit): `methods/mobihet_gen.py` (`gen_mode` step|demand|pool, `gen_pool`, `gen_refresh`,
  `gen_label` balanced|hard|absent; bảng arm `HP`; mặc định = MobiHet bit-exact), `tests/test_mobihet_gen.py` (5/5 PASS),
  `scripts/run_sim_gen.py`, `scripts/audit_gen.py`, builder `scripts/build_l4_fl.py --gen ARM [--slug S]`,
  đếm FLOP `runs/compute-gen-20261130/{count.sh,report.py,report.json}`, batch `runs/gen-full/`.
- Compute × FedAvg (panel 200): C0/H1/H2 TabM 1,051 (#6) · SAE 1,469 (#10) · MLP 1,276 (#9); **D 0,935 · 0,986 · 0,961 (#2)**;
  pool 0,923 · 0,937 · 0,929 (#2). DAGSNet ≈ 0,917 → 0,916 (không đổi hạng).

### Kết quả tới lúc dừng

- **Sim** (TB r46–50 Δ vs C0): D SAE +.0004, MLP −.0000 (PASS); mọi pool FAIL trên MLP (P16 −.012 … P1024 −.0025); H1/H2 FAIL
  trên SAE (−.0023/−.0036). TabM, DAGSNet, MLP H1/H2 chưa sim (dừng theo owner).
- **Full-scale wave 1** (đã audit): TabM P64 .837288 hạng 4/4 PASS · MLP D .876507 3/3 PASS · MLP P256 .872343 3/3 NEEDS_S43 ·
  SAE D .721357 6/6 NEEDS_S43 · SAE P256 .719253 8/6 FAIL · SAE P64R10 .719740 8/6 FAIL.
  `odixe0502/mlp-mhgen-h1-s42/1` COMPLETE, **chưa pull/audit**.
- **Ứng viên dẫn đầu: D** (sinh theo nhu cầu): compute hạng 2 trên cả 3 model nhỏ, performance trùng C0. Pool rẻ hơn chút nhưng
  hại MLP; H1/H2 không giúp.

### Kaggle — trạng thái

- Wave 1 (pool `~/.kaggle/accounts`, slug `<model>-mhgen-<arm>-s42`, dòng ledger không có `"wave": 2`): 7 COMPLETE
  (6 đã audit ở trên + `odixe0502/mlp-mhgen-h1-s42/1` chưa pull/audit); **22 kernel còn lại owner đã cancel hết** (21:30).
- **Wave 2 — dừng push 21:27 theo owner (tắt máy). 10/22 đã push (version 1, đều slot đầu của account):**

  | slug | arm | account | max_hours |
  |---|---|---|---:|
  | `pewter-beacon` | DAGSNet D | lcsinh | 9,5 |
  | `tawny-knoll` | DAGSNet H1 | sunny070306 | 9,5 |
  | `xenial-mesa` | DAGSNet H2 | sunny0703 | 9,16 |
  | `brisk-prairie` | DAGSNet P256 | ohkazu | 8,18 |
  | `russet-orchard` | DAGSNet P64 | datle211206 | 8,07 |
  | `misty-wharf` | TabM C0 | gialut | 1,5 |
  | `zephyr-bluff` | SAE C0 | hunhtnduytn | 1,5 |
  | `ochre-dune` | MLP C0 | levanloc1806 | 1,5 |
  | `willow-lattice` | TabM D | nlphk252 | 1,5 |
  | `dapple-delta` | SAE P64 | tuntrnhvminh | 1,5 |

  **12 chưa push** (thứ tự plan): `quartz-atoll` MLP P64, `hazel-ravine` TabM P256, `fjord-quarry` SAE H1, `ember-summit` MLP P64R10,
  `ivory-meadow` TabM P64R10, `amber-canyon` SAE H2, `cobalt-thicket` MLP P16, `kestrel-tundra` TabM P16, `lunar-glacier` SAE P16,
  `gilded-harbor` MLP H2, `yonder-cove` TabM H1, `umber-juniper` TabM H2. `quartz-atoll` (gialut) bị dừng khi còn chờ guard,
  chưa gửi request (state guard `finished`, không có dòng ledger); notebook dir đã xóa, dispatcher build lại.
  Ưu tiên khi push tiếp: MLP P64, TabM P256 (hoàn tất so sánh pool trên cả 3 model); các arm H và P16/P64R10 đã có tín hiệu FAIL ở
  sim (MLP pool, SAE H) nên có thể bỏ nếu owner đồng ý.
- Plan + slug ↔ arm: `../experiment/runs/gen-full/plan2.json`; dispatcher `runs/gen-full/dispatch2.py` (log `dispatch2.log`, state
  `dispatch2-state.json` = slug → owner/ref; ledger chung có `"wave": 2`). Đọc quota live (`kaggle_quota.py`), sửa `quota_at_plan`,
  rồi chạy lại để push nốt hàng chưa có trong state:
  `cd ~/project/experiment && (setsid /home/odixe/Tools/miniconda3/envs/nckh/bin/python runs/gen-full/dispatch2.py > runs/gen-full/dispatch2.out 2>&1 &)`.
  Không dùng `tkayyy` (người khác), `datninhz` 0,57 h, `fuocs2k6` 0 h, `trtai0111` (dự án khác).
- DAGSNet CAP = quota − 1 phút (ohkazu 8,18 h, datle 8,07 h có thể budget stop trước r50 ⇒ nối phiên bằng `--session 2 --parent`).

### Bước tiếp

1. Pull + audit: `cd ~/project/experiment && /home/odixe/Tools/miniconda3/envs/nckh/bin/python runs/gen-full/watch.py --once`
   (read-only; COMPLETE/ERROR → pull `runs/gen-full/pulls/` + `scripts/audit_gen.py`; CANCEL ghi `CANCELLED`). Owner 30/11:
   không cần collector chạy nền.
2. Bảng hạng: `python runs/gen-full/rank.py` (→ `rank.json`).
3. Áp luật: arm PASS cả 4 kịch bản (DAGSNet từ wave 2) và giảm compute; NEEDS_S43 ⇒ build `--seed 43` với slug mới khác hẳn,
   push qua dispatcher/guard. Dự kiến cần s43 cho D (SAE sát FedProx; DAGSNet sát FedAvg .0008).
4. Báo owner kết quả; owner quyết có nhận D làm MobiHet hay không (khi đó cập nhật `MOBIHET_HP` + bảng experiment).

### Kaggle MCP (30/11, cuối phiên)

Repo đã có Kaggle MCP như experiment ([kaggle](../../docs/operations/kaggle.md#kaggle-mcp-30112026)); helper đọc cả `accounts-veremi`.
Server native cần owner duyệt/kết nối bằng `/mcp` ở phiên mới.

### Skill/guard đã sửa trong phiên

`~/.agents/skills/kaggle-push/` (SKILL.md: nhịp push, tên khác nhau, slot 2 sau RUNNING; `scripts/push_guard.py`: 600 s/account,
60 s giữa mọi push, state boot cũ tính theo mtime). Trỏ lại từ `kaggle-training-notebook` (mobihet/experiment/10k) và `kaggle-mcp`
(experiment/10k), `../experiment/docs/operations/kaggle.md`. Local run (sim, collector, waiter) dừng 21:11; dispatcher dừng 21:27. Không còn process nào của batch.

## Trạng thái

- **Owner 24/11: MobiHet = FB-L L4 bỏ logit adjustment (`la_mode=off`, A3 của [screening LA](../../docs/research/screening-la.md))**, vẫn tên
  `mobihet`. Trục LA đóng. L4 có LA là lịch sử: r50 ở [FB-L](../../docs/research/screening-fbl.md), số liệu chuyển từ experiment vào
  [archive/l4-la-20261124](../l4-la-20261124/README.md).
- Kết quả R50 9 kịch bản, ablation, compute/byte của MobiHet nằm ở repo `~/project/experiment`:
  `../experiment/docs/research/mobihet.md`, `../experiment/docs/research/mobihet-ablation.md`.
- **Không có job nào chạy từ repo này.** Batch MobiHet (3 seed thiếu + A1/A2/A4 + đếm FLOP) chạy từ experiment, xem
  [bàn giao experiment](../../../experiment/docs/operations/continue.md) (job Codex, ledger, kết quả audit).
- `methods/mobihet_budget.py` (SHA-256 `3c18cc34…`) được notebook BERT của batch nhúng và pin trong
  `../experiment/scripts/build_bert_l4_ablation.py`. **Không sửa** khi batch còn cần build notebook BERT.

## Git / DVC

- Git `main` = `c325376`, khớp `origin/main` local lúc bàn giao. Thay đổi chưa commit còn lại ở working tree
  (skill Kaggle, `AGENTS.md`, `scripts/{gate_fbl,gate_fbl_full,run_fbl_r50,kaggle_cli_bounded,analyse_core_bottleneck,audit_sim_batch}.py`,
  `docs/operations/kaggle.md`) là của phiên trước, không thuộc việc này.
- DVC 24/11: `dvc add` + `dvc push -j 16` sáu target (hop s43 `pull`, collect r50 `s4{1,2,3}-r50-h2`, `s43-r50`, `sim-kaggle-la`);
  log `runs/dvc-push-20261124.log`. Kết quả ghi ở [backup](../../docs/operations/backup.md).

## Việc tay

- Commit `6bf6e82` (mobihet), `803a84f`, `288628e` (experiment) có trailer `Co-Authored-By:` trái quy tắc owner 30/10. Sửa cần
  rewrite + force-push `main`: owner quyết.
- 6 account lỗi token: `chiencosieuhang`, `abbafan`, `gaming3`, `goilaaiudi`, `hoangdang20t`, `trietbackup`.
- 6 account bị khóa 24/11 08:40 (`anhtruong1909`, `keocaosu`, `lelovo`, `nguyetquedo`, `novahihi`, `odixeuit`): không dùng, run đã
  chia lại (bàn giao experiment). Owner báo khi mở lại.
- (tuỳ, từ 20/11) Giải phóng 19 GB bản trùng: `rm -rf ~/project/mobihet/artifacts/fbl-hop/mh-fbl-l4-top-s4{1,2}-r50/upload`.

## Việc tiếp theo (không chặn batch)

1. Khi batch experiment xong: cập nhật bảng/tài liệu theo mục "Sau khi đủ" của bàn giao experiment; backup DVC các pull mới.
2. Owner 24/11 (chưa xóa): kiểm `~/project/fl_veremi_bert` trước khi xoá local — thay đổi FB-L chưa commit, `artifacts/fbl-hop`
   (~19 GB, chưa DVC), `runs/fbl-r50/*/audit.json` mà docs repo này trỏ tới; đưa danh sách cho owner duyệt.
3. (từ 20/11, chưa làm) dời `.dvc/cache` (~35 GB) sang ORICO rồi xoá workspace `pull/` đã DVC — chỉ khi owner yêu cầu dọn ổ.
