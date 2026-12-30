# Backup / restore — nguồn hiện hành (01/12/2026)

Trạng thái job và quyền thao tác tại [continue](continue.md). Đọc skill `repo-backup` trước push/restore/cleanup.
Bản thời DVC (lô push, cleanup, hash 16–26/11): [snapshot](../../archive/operations-20261116/backup-before-20261201.md).

## GitHub Release — MobiHet DT 5k

- Đích [draft trên odixe06/experiment](https://github.com/odixe06/experiment/releases/tag/untagged-a1fd98443308cec74429),
  tag `mobihet-dt-5k-20261202`. Asset `dt-r50-20261202-initial.csv` đã xác minh `uploaded`, 7.978 byte,
  SHA-256 `32e64025e7ab6ee1a36459a344b7c19c1a0200b0d8267395bf5e5a2869fcbd7b`.
- 03/12 đã đối chiếu SHA-256 và kích thước của 33 asset checkpoint/manifest cho 9 endpoint R50 với GitHub.
  Mẫu `minhtran0601/saffron-isle/1` đã tải lại và xác minh từng file.
- Job và log tại [bàn giao](continue.md#job-đang-chạy). Phạm vi DT và G0/NB/NC 5k. Worker tải output exact version
  sau audit, giữ biên nhận local ở `runs/gen-full/release-receipts/` và manifest SHA-256 theo ref trong Release.
  Nối các part theo thứ tự trong manifest rồi giải nén `tar --zstd -xf`. Worker kiểm một lần khôi phục trực tiếp
  từ GitHub trước publish và chỉ dọn staging tạm sau khi xác minh. Pull ở `runs/gen-full/pulls/` được giữ.

- 03/12 owner yêu cầu backup hai checkpoint nối phiên `nguyenminhtran060113/summit-bastion/1` R38 và
  `takids1909/glimmer-cairnfield/1` R37. Job `mobihet-dt-mixed-release-dec03` dùng shard đã kiểm CRC từ ORICO,
  lưu cả config, lịch sử, CM, source snapshot và manifest. Biên nhận `scope=resume-checkpoint` chỉ được ghi khi asset
  trên draft khớp kích thước và SHA-256. R38 đã xác minh 49 file trong ba part và manifest `nguyenminhtran060113--summit-bastion--v1.json`.
  Job `mobihet-dt-release-resume-dec03` đã dọn bản đóng gói R38 sau đối chiếu lại SHA-256. Hai shard R37 đã qua CRC, đang upload relay private. Đã dọn hai bản staging lỗi CRC, 4.682.844.794 byte. [Biên nhận](../../runs/gen-full/r37-invalid-stage-cleanup-dec03.json).

## GitHub Release — runs/ của repo (04/12/2026)

- Owner 04/12: backup `runs/` (gitignored, 44 GB) lên **draft** `runs-20261204` của `odixe06/mobihet` (repo public → giữ draft),
  không theo quy chuẩn tên 5k/10k. Script `runs/github-release-20261204/backup_runs.py` (chạy tiếp được): mỗi gói = thư mục ≤ 4 GB
  (thư mục lớn hơn tách đệ quy, file lẻ thành `_files`), quét credential từng file (file dính bị loại, ghi `flagged`),
  SHA-256 từng file, `tar | zstd -3` cắt part 1.900 MiB, so digest GitHub rồi xóa part, upload `<gói>.manifest.json`.
  Biên nhận `runs/github-release-20261204/receipts/`. Khôi phục: nối part theo thứ tự, `zstd -dc | tar -x` tại gốc repo.
  Không gồm `cache/` (npy dựng lại được) và `artifacts/` (trong Git). Gồm cả state DT local chưa lên release DT:
  `bergamot-rotunda` (mixed-case1 NB s43 R33), `snowdrop-quonset` (mixed-case1 NC s43 R49), `damask-grange` (BERT NB s41 R34).

- 06/12 owner: xóa local `runs/sim-gen` (4.322 file, 24.983.174.587 byte) sau khi đối chiếu 43 gói (part + manifest live đúng digest,
  SHA-256 từng file khớp manifest) và khôi phục thử `_files` + `mlp-C0-s42-r50` từ GitHub. Khôi phục: tải các part `runs__sim-gen__*`,
  nối theo thứ tự, `zstd -dc | tar -x` tại gốc repo. Script `runs/github-release-20261204/verify_delete_simgen.py`, biên nhận
  `receipts/simgen-local-deleted-20261206.json`.

- 12/12: xóa 74 file từ 10 MiB, tổng 2.680.572.546 byte. Đối chiếu SHA-256 từng file và digest asset trên Release, tải lại một gói `runs/gen-row` và khôi phục mẫu trùng SHA-256. Tra [index và lệnh khôi phục](release-restore.md).
- 12/12: owner duyệt xóa `cache/` (86 file, 2.034.176.868 byte) và bản sao dở trên ORICO. Mảng split do `core/data.py` tạo từ dữ liệu nguồn. Chỉ mục phiên dựng lại bằng `scripts/build_sessions.py`.

## Đích

- Git `https://github.com/odixe06/mobihet.git`, branch `main`.
- OneDrive không còn dữ liệu repo này (dọn 30/12/2026). Release **draft** `onedrive-20261230` của repo này giữ: ZIP kết quả DVC (2 part), ZIP `mobihet-l4-la`,
  bundle history đời trước (`mobihet-legacy-history.bundle`), `backup-receipt.json`, compat của `mobihet-archive-veremi-v1`; kiểm bằng `SHA256SUMS`. Giữ draft vì repo public.
  Bundle `mobihet.bundle` đã bỏ: head `c325376` có trên GitHub.
- Repo **không còn DVC** (gỡ 26/11). Owner chỉ giữ DVC cho `experiment` và `experiment_10k_clients`.

## Gỡ DVC — 26–27/11/2026

- Đã gỡ `.dvc/`, `.dvcignore`, 310 pointer `*.dvc` (pointer cũ còn trong lịch sử Git, commit `c325376`); xóa kho
  `NCKH/veremi_build/mobihet/dvc-storage` (17.690 object, 196,2 GB, vào thùng rác OneDrive) và cache local `.dvc/cache`.
  Trước đó copy 155 blob (29 MB) của `experiment/runs/recovery-20261120/references/dagsnet-l4/mh-fbl-l4-top-s4{1,2}-r50.dvc`
  sang cache của `experiment`.
- 26/11: 125 blob checkpoint của ba run L4 có LA (`mh-fbl-l4-top-s4{1,2,3}-r50`, 28,6 GiB) vào thùng rác OneDrive, xóa cả bản local;
  biên nhận `runs/onedrive-l4-recovery-20261126/`.
- 27/11: xóa 52 checkpoint `*.pt` + 4 `inductor-cache.tar` (13,3 GB) trong output cũ; danh sách
  [receipts/dvc-removal-20261127-deleted-files.tsv](receipts/dvc-removal-20261127-deleted-files.tsv). Phần còn lại (44.649 file,
  2,42 GB: CM, metrics/history, log, csv, source snapshot) đóng gói thành `mobihet-dvc-results-20261127.zip` (nay ở Release draft `onedrive-20261230`; `cat …zip.part* > …zip`)
  (2.256.165.058 byte, SHA-256 `670ae8d126335374de36b4a168d000d380f4df562b35610fc4f74ec40ba9bbfc`; `MANIFEST.json` trong ZIP ghi
  SHA-256 từng file).

## Restore

`dvc pull` không còn dùng được. Kết quả cũ: giải nén ZIP trên tại gốc repo (giữ đường dẫn tương đối), kiểm theo `MANIFEST.json`.
Code, docs, metadata run nằm trong Git. Kết quả mới (GEN) nằm ở `runs/{gen-full,compute-gen-20261130,gen-row}/` của repo này (gitignored; dời từ experiment 01/12); `runs/sim-gen` chỉ còn trên Release `runs-20261204`.

## Quy tắc

Git stage/push chỉ phạm vi owner giao; không credential/notebook inlinekey, không `Co-Authored-By:`. Git bundle tạo `--all`, verify rồi mới thay bản trên mount.
Quyền backup không cho phép cleanup; xóa chỉ khi owner yêu cầu, sau khi xác minh bản sao.
