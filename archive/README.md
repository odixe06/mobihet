# Archive — không thuộc tuyến làm việc hiện tại

Lưu bằng chứng và code đã nghỉ, không xóa lịch sử. **Không đọc, tìm kiếm hoặc nạp thư mục này trong phiên thông thường.**
Chỉ mở khi owner yêu cầu tra lịch sử/khôi phục cụ thể. Tri thức còn dùng đã tổng hợp trong `LESSONS.md` và tài liệu active.

- `legacy-v1/`: toàn bộ lịch sử MobiHet v1, giữ nguyên byte.
- `docs/research/`: kết quả/spec đến hết R/V (dời 05/11 gồm P/Q/R/V, figure, launch JSON), kế hoạch đã được thay thế.
- `docs/notion/`: draft và script sinh trang Notion đã xong.
- `docs-20261107/`, `docs-20261109/`, `docs-20261113/`: tài liệu dời theo đợt, mỗi thư mục có README chỉ mục.
- `handoffs/`: snapshot bàn giao cũ, không phải trạng thái hiện tại.
- [`mobihet-pre-dt/`](mobihet-pre-dt/README.md): T3/CBB, tổng hợp lịch sử và chỉ mục L4 trước DT.
- `l4-la-20261124/`: MobiHet **L4 có logit adjustment** (24/11/2026, thay bằng MobiHet = L4 bỏ LA): hàng kết quả, compute,
  byte, ablation A1–A4 và tài liệu chuyển từ repo `~/project/experiment`. README thư mục đó ghi nguồn và artifact.
- `scripts/`, `methods/`, `tests/`: code riêng batch N→V đã đóng; không dùng trực tiếp từ archive, import giả định đường dẫn cũ.
- `move-manifest.json`: đường dẫn cũ → mới và hash kiểm di chuyển. Khôi phục đúng đường dẫn cũ nếu cần chạy code lịch sử.

Tài liệu và link nội bộ trong archive được đóng băng; kiểm link active không duyệt archive. Artifact nặng quản lý qua DVC,
không chứa trong Git. Khôi phục artifact xem tài liệu backup hiện tại.
