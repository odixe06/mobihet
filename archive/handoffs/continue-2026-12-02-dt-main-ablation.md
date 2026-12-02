> Snapshot 02/12/2026 10:50 của bàn giao sống; trạng thái hiện hành: [continue](../../docs/operations/continue.md).

# Bàn giao sống — 02/12/2026 10:25 (MobiHet DT chính: wave 9/10 chạy; ablation DT wave 11 đang push, wave 12 chờ test BERT)

Snapshot trước đó: [30/11 GEN wave 2](continue-2026-11-30-gen-wave2.md),
[24/11 trước compact](continue-2026-11-24-before-compact.md).

## Đang làm: GEN — bộ sinh synthetic rẻ hơn cho MobiHet

Luật khóa, compute, sim, bảng full-scale: [screening-gen](../../docs/research/screening-gen.md). **Code** ở repo `~/project/experiment` (`methods/mobihet_gen.py`, `scripts/{build_l4_fl,run_sim_gen,audit_gen}.py`, `notebooks/<slug>/`);
**run/batch** ở repo này: `runs/{gen-full,sim-gen,compute-gen-20261130,gen-row}/` (owner 01/12: dời từ experiment; script batch
trỏ `REPO`/`ROOT` về experiment cho code, output ghi ở đây; gitignored, chưa backup).

**Mục tiêu owner (30/11):** giảm compute phần sinh synthetic của MobiHet (L4 bỏ LA, `MOBIHET_HP`), performance tăng hoặc chênh ít,
không tụt hạng ở 4 kịch bản (DAGSNet #2, TabM #4, SAE #6, MLP #3). Arm s42 so với TB 3 seed của 14 phương pháp khác, không thay hàng nào.
Cách phương pháp ngay trên/dưới < .001 ⇒ chạy seed 43, xét TB s42/s43. Không ghi hàng mới vào `experiments/` khi owner chưa duyệt.

**Kết quả 01/12 (17/17 audit PASS r50):**
- **D (sinh theo nhu cầu)** giữ hiệu năng ở cả 4 backbone (Δ C0 −.0002…+.0005), compute 0,935–0,986× (từ 1,05–1,47×), hạng compute 2.
  TabM 4/4 và MLP 3/3 PASS; **SAE 6/6 và DAGSNet 2/2 NEEDS_S43** (sát phương pháp ngay dưới .0005/.0006).
- **Pool đóng:** DAGSNet P64 −.024 (hạng 8), P256 −.014 (hạng 6); SAE P* tụt 2 hạng. **H1/H2 đóng** theo luật sim (SAE < −.002).
- D đã là sàn FLOP: sinh mỗi step/round/một lần cho mọi round cùng FLOP nếu mỗi dòng train là dòng mới (chi tiết ở screening-gen).

**Bậc 2 (owner 01/12):** giảm chi phí mỗi dòng (DT chính xác, LR32/LR8/DG xấp xỉ) và tái dùng dòng (DR2/DR3 cố định, DA theo ngưỡng
loss — τ chưa khóa). Thiết kế + luật: [screening-gen, mục "Bậc 2"](../../docs/research/screening-gen.md). Owner 01/12: **bỏ 12 hàng pool/H còn
lại của `plan2.json`**; push full-scale DT/DR2/DR3 ngay, song song sim (LR/DG chờ sim).

### Tóm tắt 02/12 10:25 (đọc trước)

- **Quyết định owner 02/12:** DT = phương án chính (chạy đủ 9 kịch bản × s41/42/43); ablation chốt 3 arm G0/NB(giữ floor 16)/NC
  (bỏ Q0, K4, train local thuần); ablation 5k trước 10k; **model nhỏ trước, trên account ít quota**; model lớn trên account nhiều quota.
- **Job nền (đều `setsid`, thư mục `runs/gen-full/`):** `watch.py` (collector, PID `watch.pid`, log `watch.log`, tự retry pull lỗi mạng ≤3),
  `cont.py` (nối phiên đơn model/BERT dừng < r50: cùng owner, slug mới, ≥15 phút sau COMPLETE; mixed ⇒ `CONT_MIXED` cho người;
  log `cont.log`), `dispatch11.py` (wave 11, log `dispatch11.log`). Wave 9/10 push xong (8/8, 9/9). Monitor lỗi của phiên Claude
  chỉ là tiện ích (chết theo phiên).
- **Wave 12** (`plan12.json`, `dispatch12.py`, 45 hàng: CNN-BiGRU, DAGSNet, mixed case3/case1, BERT × 3 arm × 3 seed, account nhiều
  quota trước): **chưa launch** — chờ `tests/test_mobihet_dtabl_bert.py` (GPU: `none` ≠ gen DT ⇒ đang chạy lại trên CPU để tách
  nondeterminism GPU khỏi lỗi code). `dispatch11.py.next`/`dispatch12.py.next`: bản đọc status lười (nhanh hơn) — thay vào khi
  không có push đang chạy rồi restart dispatch11.
- **Code 10:10:** `methods/mobihet_dtabl.py` thành một class `Method(DTAblation, Gen)` cho mọi arm (G0 đặt `km=1`, không sinh dòng)
  vì harness FLOP chỉ bọc class; G0 mới = bản factory cũ bit-exact (MLP/TabM/SAE, 2 round). Kernel G0 đẩy trước 10:10
  (`ohkazu/vivid-machair`) chạy bản factory (cùng hàm). NC: `_draw` tổng khối tất định. **Không sửa `methods/` nữa** khi BERT/DAGSNet
  ablation cần nối phiên (builder BERT so source cha).
- **FLOP local:** `runs/compute-dtabl-20261202/count.sh` + `report.py` (đếm lại sau đổi class; trace cũ rỗng ở `empty-trace-20261202/`).
- **Byte:** DT = MobiHet cùng seed trong `artifacts/communication-budget/communication_per_run.csv` (cách tính measured).
- **Bản 10k DT:** chưa làm (repo 10k có phiên khác đang chạy; quota tuần này ưu tiên ablation 5k).

### Trạng thái job (02/12 08:30)

**Thu 02/12 06:17 (collector) + audit lại 08:25:** wave 6 (`quartz-fjord`, `tundra-lumen`) và wave 7 (`birch-sundial`,
`cobalt-meadow`) COMPLETE, audit PASS r50 ⇒ **DT PASS 4/4** (TB s42/s43 giữ hạng 2 DAGSNet, 6 SAE), CNN-BiGRU DT hạng 3, Δ cùng seed
≤ .0001. Bảng: [screening-gen "DT s43 + CNN-BiGRU"](../../docs/research/screening-gen.md). Collector cũ chết sau 06:17 (không log CRASH).
**Còn chạy:** wave 8 FeatureBERT `thuyanh316/dorado-thicket/1` s42, `khunglongtrex/ember-coulee/1` s43 (RUNNING 08:25, start 01:35,
max 11,5 h ⇒ chậm nhất ≈ 13:05; nhiều khả năng cần phiên 2). Collector `watch.py` chạy nền lại từ phiên Claude 02/12 08:3x
(task nền; phiên mất ⇒ `watch.py --once`). Phiên 2 BERT: ≥ 15 phút sau COMPLETE + audit phiên 1, slug mới, cùng owner.

**Wave 9 (owner 02/12: MobiHet DT = phương án chính, chạy đủ kịch bản experiment × s41/42/43)** — `plan9.json`, `dispatch9.py`
(launch 09:00, PID `dispatch9.launch.pid`, log `dispatch9.log`, ledger `"wave": 9`): BERT s41 `harrow-glade` (11,5 h, cần phiên 2),
DAGSNet s41 `flint-cove` (11 h), CNN-BiGRU s41 `moss-lantern` (7,5 h), TabM s41 `crane-hollow` / s43 `pebble-strand`, SAE s41
`sorrel-ridge`, MLP s41 `tarn-whistle` / s43 `wicker-bight` (1,5 h). Owner chính theo `plan9.json` (fallback outlookcheck, takids1909,
telannass). Quota live 09:00: `quota-1202.json`. Collector `watch.py` chạy detached (setsid, PID `watch.pid`) từ 10:06, tự thử lại pull lỗi mạng (≤ 3 lần); `cont.py` nối phiên (log `cont.log`).
Push 09:04/09:06 lỗi `ConnectTimeout` (flint-cove, moss-lantern): kiểm `kernels.get denied` = kernel không tồn tại ⇒ trả về
pending, push lại OK 09:14/09:21; `dispatch9.py`/`dispatch10.py` nay tự làm bước này (`RETRY`).
**Wave 10 (mixed DT)** — `plan10.json`, `dispatch10.py` (log `dispatch10.log`): case1 `lumen-gully`/`sable-fathom`/`quiver-dale`,
case3 `tansy-outcrop`/`ermine-shoal`/`bracken-loft`, case2 `gossamer-ford`/`nettle-cairn`/`opal-wharf` (s41/42/43). Code mới ở
experiment: `methods/mobihet_gen_mixed.py`, `scripts/run_mixed_gen.py`, `build_mixed_l4.py --gen/--slug`, `audit_gen.py` nhận mixed;
`tests/test_mobihet_gen_mixed.py` PASS (C0 = MobiHet mixed bit-exact, DT 2 round khỏe).
**Còn thiếu:** phiên 2 BERT s41/s42/s43 (sau COMPLETE + audit + 15 phút, cùng owner).
**Ablation MobiHet DT (owner 02/12: G0, NB giữ floor 16, NC)** — code experiment: `methods/mobihet_dtabl.py` (+ `_mixed`),
`scripts/run_mixed_dtabl.py`, `--dtabl` ở `build_l4_fl.py`/`build_bert_l4_ablation.py`/`build_mixed_l4.py`, `audit_gen.py` nhận
manifest `dtabl`. Test `tests/test_mobihet_dtabl.py` PASS (GPU + CPU; mixed nb/nc đang chạy), `tests/test_mobihet_dtabl_bert.py` chưa chạy
(cần trước khi push BERT). Thiết kế: experiment `docs/research/mobihet-ablation.md` mục "Ablation MobiHet DT".
**Wave 11 (owner 02/12: ablation 5k, model nhỏ trước, account ít quota trước)** — `plan11.json` (36 hàng: TabM/SAE/MLP × G0/NB/NC × 3
seed, rồi mixed case2), `dispatch11.py` (launch 09:59; chọn account quota tăng dần; tính slot của wave khác qua `watch-state.json`).
Wave 9 push xong 8/8 (09:55). FLOP local: `runs/compute-dtabl-20261202/count.sh` (SAE/MLP/TabM × none/g0/nb/nc).
**Kế tiếp:** wave lớn (CNN-BiGRU, DAGSNet, mixed case1/3, BERT) sau test BERT; đếm FLOP Kaggle cho backbone lớn; bản 10k DT.
Quota sau wave 9+10 ≈ 607 h; ablation 9 kịch bản × 3 arm × 3 seed ước ≈ 530 h; bản 10k DT chưa làm (repo 10k có phiên khác đang chạy).

### Trạng thái job (01/12 22:50, cũ)

**Không còn job nào chạy.** Wave 3–5 + D s43: collector `watch.py --once` 22:50 thu 3 kernel DAGSNet cuối (`lilac-tarn` LR32,
`aspen-quay` DR5, `dusk-meridian` DR10) ⇒ `BATCH_DONE` 65 ref, mọi hàng audit PASS r50. Collector nền đã chết sau 18:27 (không log CRASH).
Dispatcher 2–5 đã thoát. Kết quả: [screening-gen "Bậc 2 — full-scale"](../../docs/research/screening-gen.md).

**Kết quả bậc 2 (01/12 tối):** D PASS 4/4 bằng TB s42/s43 (SAE .728275 hạng 6, DAGSNet .905612 hạng 2). DT = D (Δ ≤ .0001, rẻ hơn
0,5–1,9 %), NEEDS_S43 ở SAE + DAGSNet. LR32 rẻ hơn DT ≤ 0,7 % nhưng SAE −.0010 (hạng 7 ở s42). DR2…DR10 FAIL (DAGSNet −.0019…−.0090).

**Wave 6 (owner 01/12 tối: DT s43 SAE + DAGSNet)** — `plan6.json`, `dispatch6.py` (PID `dispatch6.pid`, log `dispatch6.log`), ledger
`"wave": 6`: DAGSNet `minhtrit06/quartz-fjord` (push 22:54, max 11 h, ≈ 6,7 h), SAE `yellowbalm/tundra-lumen` (push 22:55, max 1,5 h); dispatcher xong `ALL_PUSHED_OR_STOPPED`. Quota live
22:5x: `quota-1201-night.json`. Collector `watch.py` chạy nền từ phiên Claude này (task nền, thoát sau `BATCH_DONE`; `_dispatch_done`
trỏ `dispatch6.pid`). Phiên mất ⇒ kiểm `ps -p $(cat runs/gen-full/watch.pid)`, thu bằng `watch.py --once`.

**Wave 7–8 (owner 01/12 tối: DT s42 + s43 trên CNN-BiGRU và FeatureBERT, xem độ ổn định seed):**
- Wave 7 CNN-BiGRU (`plan7.json`, `dispatch7.py`, xong 23:17): `trietbackup/birch-sundial` s42, `tamnp2807/cobalt-meadow` s43 (max 7,5 h;
  MobiHet CNN-BiGRU train 4,5 h).
- Wave 8 FeatureBERT (`plan8.json`, `dispatch8.py`, builder `scripts/build_bert_l4_ablation.py --gen DT --slug`):
  `thuyanh316/dorado-thicket` s42, `khunglongtrex/ember-coulee` s43, max 11,5 h. BERT L4 s42 tới r45 trong một phiên ⇒ gần chắc cần
  **phiên 2** cùng owner (`--session 2 --parent <owner>/<slug>`, slug mới khác hẳn, ≥ 15 phút sau COMPLETE + audit phiên 1).
  Watcher ghi `NEEDS_CONTINUATION` (event `inspect`) cho phiên 1.
- Code thêm 01/12 ở experiment: `methods/mobihet_gen.py` fallback import `mobihet_budget` (harness BERT), `scripts/audit_gen.py`
  SCENARIO + CNN-BiGRU/FeatureBERT, `scripts/build_bert_l4_ablation.py` `--gen`/`--slug`, test `tests/test_mobihet_gen_bert.py`
  ALL PASS (C0 bit-exact budget, DT |dx| 1,6e-5, dòng D = DT). `tests/test_mobihet_gen.py` vẫn PASS.
- Watcher: `_dispatch_done` giờ kiểm mọi `dispatch*.pid` còn sống (lần khởi sau). TB seed: `runs/gen-full/rank_seed.py`.

**Bước tiếp:**
1. ~~TB s42/s43 DT SAE/DAGSNet~~ xong 02/12: DT PASS 4/4. **Owner 02/12: DT là phương án chính.** Chưa sửa `MOBIHET_HP` trong code
   (audit/ablation cũ đọc nó); chờ owner duyệt bộ ablation MobiHet DT.
2. FeatureBERT DT: thu phiên 1, nối phiên 2 nếu < r50, rồi so cùng seed với MobiHet BERT (s42 .912346, s43 .913103). `rank.py` chưa tách seed
   (TB seed tính bằng script phiên, cùng luật).

### Lệnh và đường dẫn

- Batch (repo này): `runs/gen-full/` — `plan.json` (wave 1), `plan2.json` + `dispatch2.py` (wave 2), `plan3.json` + `dispatch3.py` (wave 3),
  ledger chung `push-ledger.jsonl`, collector `watch.py` (state `watch-state.json`, log `watch.log`, log pull `watch-logs/`),
  pulls `pulls/<owner>/<slug>/` (+ `gen-audit.json`), hạng `rank.py` → `rank.json`.
- Pull + audit một lượt (read-only): `/home/odixe/Tools/miniconda3/envs/nckh/bin/python runs/gen-full/watch.py --once`.
  Ref lỗi pull (vd `ConnectTimeout`) bị ghi `FAILED` và không tự thử lại: thu lại bằng `watch.collect(ref, "COMPLETE")` rồi lưu state
  (01/12 đã làm cho `tawny-knoll`, `brisk-prairie`; hàng có `recollected: true`).
- Arm mới nằm trong `methods/mobihet_gen.py` `HP` (`--gen DT|LR32|LR8|DG|DR2|DR3`); `audit_gen.py` so knob `gen_*` theo `HP`.
- Build kernel (cwd experiment): `scripts/build_l4_fl.py --owner O --backbone B --seed 43 --gen D --npy-cache runs/recovery-20261120/after-boot/mobihet-npy-preflight.json --slug S --max-hours H`.
  Slug mới khác hẳn mọi slug đã dùng (skill `kaggle-push`); push qua `kaggle_as.py` (guard 10 phút/account, 1 phút giữa mọi push).
  Thời gian thực s42: DAGSNet D 7,0 h, model nhỏ ≈ 0,8 h. DAGSNet cần account ≥ CAP + 1 phút.

## Kaggle — account

- **Roster = account còn file credential/token trên máy** (`~/.kaggle/accounts/`, `~/.kaggle/accounts-veremi/`; 41 account 02/12: owner thêm 4 account token-only, introspect OK).
  Account đã bị owner gỡ API/credential khỏi máy là account **không còn truy cập**, không nhắc lại trong docs sống.
- Không dùng: `tkayyy` (người khác), `trtai0111` (dự án khác).
- Quota live 01/12 08:5x (`runs/gen-full/quota-1-1201.json`, `quota-veremi-1201.json`): 17 account pool `accounts` còn
  30 h, 6 account ≈ 28,8–29,5 h (`minhtriethihi`, `thuyanh316`, `khunglongtrex`, `takids1909`, `odixe0502`, `telannass`); veremi:
  `gialut` 6,92, `hunhtnduytn` 6,58, `levanloc1806` 6,56, `lcsinh` 6,09, `nlphk252` 4,91, `sunny070306` 4,53, còn lại < 2 h.
  DAGSNet s43 (≈ 7 h) phải ở pool `accounts`. Đọc lại quota trước push.
- Kaggle MCP: [kaggle](../../docs/operations/kaggle.md#kaggle-mcp-30112026). Server native cần owner kết nối bằng `/mcp`.

## MobiHet (nền)

- Owner 24/11: **MobiHet = FB-L L4 bỏ logit adjustment** (`la_mode=off`), tên `mobihet`. Kết quả R50 9 kịch bản, ablation, compute/byte
  ở repo experiment ([MobiHet](../../../experiment/docs/archive/mobihet-pre-dt/mobihet.md)). L4 có LA là lịch sử ([archive](../l4-la-20261124/README.md)).
- `methods/mobihet_budget.py` được `../experiment/scripts/build_bert_l4_ablation.py` pin theo SHA-256: **không sửa**.

## Git / backup

- Git `main` = `ba4f5db` (= `origin/main` lúc bàn giao 30/11). Working tree có thay đổi chưa commit từ các phiên trước (skill Kaggle,
  `AGENTS.md`, script gate/audit, docs) và docs 01/12; chưa được yêu cầu commit.
- DVC đã gỡ khỏi repo 26/11; kết quả cũ ở ZIP OneDrive ([backup](../../docs/operations/backup.md)). Pull GEN nằm ở `runs/gen-full/pulls/`
  (chưa backup).

## Việc tay

- Commit có trailer `Co-Authored-By:` trái quy tắc owner 30/10 (`6bf6e82`, `822406b`, `f01529d`, `ba4f5db` ở mobihet; `803a84f`,
  `288628e` ở experiment). Sửa cần rewrite + force-push `main`: owner quyết.
