# Khôi phục file từ GitHub Releases

- [Index file ≥ 10 MiB](receipts/release-files-20261212.tsv) ghi đường dẫn repo, số byte, SHA-256, tag, manifest, asset theo thứ tự và trạng thái local lúc rà soát. `deleted` là file đã dọn ngày 12/12/2026. `previously-absent` là checkpoint có trên SSD Release và đã vắng khi rà soát.
- [Index 223 gói](receipts/release-packs-20261212.tsv) tra theo thư mục, gồm các gói `runs/sim-gen` đã xóa ngày 06/12. Manifest của từng gói liệt kê đường dẫn và SHA-256 từng file.

Hai Release thuộc `odixe06/mobihet`. [Gói runs](https://github.com/odixe06/mobihet/releases/tag/runs-20261204) · [Checkpoint SSD](https://github.com/odixe06/mobihet/releases/tag/archive-ssd-20261205).

## Tải một file trong gói

Chạy từ gốc repo. Thay `target`, `parts` và `sha` bằng giá trị từ index, hoặc tra SHA-256 trong manifest nếu file chỉ có trong index gói. Với gói nhiều part, ghi mọi tên asset vào mảng `parts` theo đúng thứ tự. Dùng thư mục tạm trên ổ đủ chỗ cho toàn bộ part và file cần lấy.

```bash
set -euo pipefail
target=runs/gen-row/count-mlp-D/models/r001.pt
parts=(runs__gen-row.tar.zst.part000)
sha=REPLACE_WITH_FILE_SHA256
tmp=$(mktemp -d)
for part in "${parts[@]}"; do
  gh release download runs-20261204 -R odixe06/mobihet -p "$part" -D "$tmp"
done
mkdir "$tmp/out"
(
  cd "$tmp"
  cat -- "${parts[@]}" | zstd -dc | tar -x -C out -- "$target"
  cd out
  printf '%s  %s\n' "$sha" "$target" | sha256sum --check
)
mkdir -p -- "$(dirname -- "$target")"
cp -n -- "$tmp/out/$target" "$target"
```

Sau khi xác nhận file đích, xóa thư mục tạm `$tmp` để lấy lại dung lượng. `cp -n` giữ bản đang có tại đích.

## Tải checkpoint SSD

Dùng tag `archive-ssd-20261205` và tên asset trong cột `ordered_assets`. Tải bằng `gh release download archive-ssd-20261205 -R odixe06/mobihet -p "$asset" -D "$tmp"`, kiểm SHA-256 theo index, rồi chép vào đường dẫn trong cột `path`.

## File chỉ có local (12/12/2026)

File ngoài Git và ngoài hai Release trên (50.393 file, 2,7 GB: `artifacts/`, `evidence/`, `archive/`, ...) nằm ở draft release
`local-only-20261212` (`mobihet-local-only-20261212.tar.zst.part000..001`, `SHA256SUMS`, danh sách `*.files.txt`).
Khôi phục tại gốc repo: `sha256sum -c SHA256SUMS && cat mobihet-local-only-20261212.tar.zst.part* | zstd -dc | tar -x`.
Sau bước này thư mục local đã xóa; clone lại + tải 3 Release là đủ.
