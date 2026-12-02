# MobiHet — điểm vào dự án

Đọc CONTEXT → [LESSONS](LESSONS.md) → [bài học vận hành](docs/operations/lessons.md) → [bàn giao sống](docs/operations/continue.md).
Không nạp `archive/` mặc định.

Federated IDS V2X trên VeReMi NextGen v4:5.343xe nhận,77input,16lớp; mỗi xe giữ model riêng.
Cơ chế trao thống kê/xác suất, hỗ trợ khác kiến trúc; không realrows/model/gradient/BN.

## Trạng thái — 02/12/2026 (+07)

**Phương pháp chính là [MobiHet DT](../experiment/docs/research/mobihet-dt.md).** Kết quả, job và bước tiếp ở
[bàn giao](docs/operations/continue.md). Các run MobiHet và ablation trước DT ở [trial](../experiment/docs/trial/README.md).

`methods/mobihet_budget.py` mặc định `la_mode=full` để tái lập lịch sử. Builder BERT của experiment pin SHA file này.
Account dùng được theo roster credential local. [Backup](docs/operations/backup.md).

## Quy tắc đang dùng

- [Protocol](docs/research/protocol.md) đồng nhất; headline round50, không best-round/HP qua test; audit đủ10metric và guard phụ.
- Core/CBB/KM50 là đối chứng lịch sử, không thay số T3. Baseline SCAFFOLD loại.
- Giữ verdict cũ; không đổi tên nhánh FAIL để chạy lại. Mixed-model/SecAgg/DP chưa được chứng minh.
- COMPLETE/exit0 không thay artifact audit; không sửa source/ledger worker đang sở hữu; không xóa artifact/cache.

| Cần biết | Mở |
|---|---|
| Job/owner/bước tiếp/việc tay | [Continue duy nhất](docs/operations/continue.md) |
| Bộ sinh synthetic rẻ hơn (GEN) đang ở đâu? | [GEN](docs/research/screening-gen.md) |
| Xây lại phương pháp và những gì đã thử | [Task brief](task_brief.md), [LA](docs/research/screening-la.md), [FB-L](docs/research/screening-fbl.md), [FB](docs/research/screening-budget.md), [Lite2](docs/research/screening-lite2.md), [tried index](docs/research/tried-methods-index.md) |
| Compute đo thế nào (useful/executed/tổng) | [Compute harness](docs/research/compute-harness.md) |
| Ablation DT và compute? | [G0/NB/NC](../experiment/docs/research/mobihet-ablation.md) |
| Kết quả trước DT? | [Trial](../experiment/docs/trial/README.md) |
| Nền cũ T3/CBB (lịch sử) | [Method](docs/research/method.md), [comparison](docs/research/comparison.md) |
| Dataset/model/máy | [Knowledge](knowledge/README.md) |
| Chạy/audit/backup | [Operations](docs/operations/README.md), [scripts](scripts/README.md) |

Kết quả→docs/research; job→continue; dữ kiện bất biến→knowledge; bài học→hai lessons.
[Bản đồ docs](docs/README.md). Lịch sử vận hành ra khỏi tuyến đọc; chỉ mở archive khi cần evidence cụ thể.
