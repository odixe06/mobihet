# Backup / restore — nguồn hiện hành (01/12/2026)

Trạng thái job và quyền thao tác tại [continue](continue.md). Đọc skill `repo-backup` trước push/restore/cleanup.
Bản thời DVC (lô push, cleanup, hash 16–26/11): [snapshot](../../archive/operations-20261116/backup-before-20261201.md).

## GitHub Release — MobiHet DT 5k

- Đích [draft trên odixe06/experiment](https://github.com/odixe06/experiment/releases/tag/untagged-a1fd98443308cec74429),
  tag `mobihet-dt-5k-20261202`. Asset `dt-r50-20261202-initial.csv` đã xác minh `uploaded`, 7.978 byte,
  SHA-256 `32e64025e7ab6ee1a36459a344b7c19c1a0200b0d8267395bf5e5a2869fcbd7b`.
- Job và log tại [bàn giao](continue.md#job-đang-chạy). Phạm vi DT và G0/NB/NC 5k. Worker tải output exact version
  sau audit, giữ biên nhận local ở `runs/gen-full/release-receipts/` và manifest SHA-256 theo ref trong Release.
  Nối các part theo thứ tự trong manifest rồi giải nén `tar --zstd -xf`. Worker kiểm một lần khôi phục trực tiếp
  từ GitHub trước publish và chỉ dọn staging tạm sau khi xác minh. Pull ở `runs/gen-full/pulls/` được giữ.

## Đích

- Git `https://github.com/odixe06/mobihet.git`, branch `main`.
- Git bundle `NCKH/veremi_build/mobihet/mobihet.bundle` + `backup-receipt.json` trên OneDrive (rclone mount
  `/home/odixe/Cloud/OneDrive`); bundle đời trước ở `mobihet-legacy/`. Kiểm mount thật trước ghi. Google Drive không dùng làm fallback.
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
  2,42 GB: CM, metrics/history, log, csv, source snapshot) đóng gói thành `NCKH/veremi_build/mobihet/mobihet-dvc-results-20261127.zip`
  (2.256.165.058 byte, SHA-256 `670ae8d126335374de36b4a168d000d380f4df562b35610fc4f74ec40ba9bbfc`; `MANIFEST.json` trong ZIP ghi
  SHA-256 từng file).

## Restore

`dvc pull` không còn dùng được. Kết quả cũ: giải nén ZIP trên tại gốc repo (giữ đường dẫn tương đối), kiểm theo `MANIFEST.json`.
Code, docs, metadata run nằm trong Git. Kết quả mới (GEN) nằm ở `runs/{gen-full,sim-gen,compute-gen-20261130,gen-row}/` của repo này (gitignored, chưa backup; dời từ experiment 01/12).

## Quy tắc

Git stage/push chỉ phạm vi owner giao; không credential/notebook inlinekey, không `Co-Authored-By:`. Git bundle tạo `--all`, verify rồi mới thay bản trên mount.
Quyền backup không cho phép cleanup; xóa chỉ khi owner yêu cầu, sau khi xác minh bản sao.
