# Nghiên cứu hiện hành

Phương pháp chính là **[MobiHet DT](../../../experiment/docs/research/mobihet-dt.md)**. Kết quả và screening tại
[GEN](screening-gen.md). Thiết kế ablation tại [G0/NB/NC](../../../experiment/docs/research/mobihet-ablation.md).
Các thử nghiệm MobiHet trước DT ở [archive](../../archive/mobihet-pre-dt/README.md).
[Protocol](protocol.md) áp dụng chung cho mọi ứng viên.

| câu hỏi | tài liệu chính |
|---|---|
| Bộ sinh synthetic rẻ hơn (D/pool/H1/H2): luật, compute, sim, full-scale? | [GEN](screening-gen.md) |
| MobiHet bỏ LA thế nào (A3), A3m/A3x vì sao đóng? | [LA](screening-la.md) |
| Cải thiện F1 / phương pháp mới: bắt đầu từ đâu, họ nào đã đóng? | [sổ tay xây dựng phương pháp](method-building-brief.md) |
| Cơ chế X đã thử chưa, ở study nào, kết quả? | [index phương pháp đã thử](tried-methods-index.md) |
| A1/B19 thử sửa generator theo nhầm lẫn thế nào, vì sao dừng? | [B19](screening-boundary-b19.md), [sổ tay §5](method-building-brief.md) |
| Nền CBB/T3 từng đề xuất gì? | [Proposal lịch sử](../../archive/mobihet-pre-dt/proposal.md) |
| Core được chọn ra sao, bank r50 thế nào? | [F50](results-f50.md) |
| Lossless CDF đã chứng minh gì và bao nhiêu byte? | [L50](results-l50.md) |
| Oracle/prior/Q/floor đã kết luận gì? | [results-y50](results-y50.md) |
| Generator nào đã thử, vì sao đóng băng KM16? | [catalog generator](generators.md) |
| Luật và kết quả sim fold val b1–b8 (KM ra đời thế nào)? | [screening-sim-foldval](screening-sim-foldval.md) |
| KM full-scale r50 đạt gì? | [screening-km50](screening-km50.md) |
| Codec lite6, sim b9/b10, pilot full-scale lite6? | [screening-km-lite](screening-km-lite.md) |
| Đề xuất cải tiến ngoài generator, sim b11, privacy? | [catalog đề xuất](improvement-proposals.md) |
| Batch theo thứ tự: B13 module, B14 uplink, B15 SAM, B16 mean-KD, B17 macro, B18 nguồn ngoài fit — FAIL gì? | [B13](screening-module-b13.md), [B14](screening-uplink-b14.md), [B15](screening-sam-b15.md), [B16](screening-mean-b16.md), [B17](screening-macro-b17.md), [B18](screening-source-b18.md) |
| B20 giảm compute tại xe (SH/SM/SD): luật, sim, full-scale? | [B20](screening-compute-b20.md), [phụ lục luật](screening-compute-b20-addendum.md) |
| B21 liều synthetic theo cỡ xe × pha lịch (T1–T5, T4F floor 48): bằng chứng cohort, arm, luật? | [B21](screening-dose-b21.md) |
| Lite2 (xây lại 16/11): cắt byte bootstrap + liều 8 dòng, arm và gate sim→pilot→full? | [Lite2](screening-lite2.md) |
| FB (17/11): ngân sách dòng cố định, synthetic thay dòng thật ở xe lớn để compute ≤ 1,01× FedAvg — arm, estimator, gate? | [FB](screening-budget.md) |
| FB-L (18/11): chọn dòng thật theo loss cũ trong ngân sách FB, sim DAGSNet + BERT — arm, gate? | [FB-L](screening-fbl.md) |
| Harness đo compute chung cho MobiHet và baseline? | [compute harness](compute-harness.md) |
| Băng thông từng gói, codec study, combo r20/r50 (CBB vs CQ8)? | [screening-codec](screening-codec.md) |
| Nút thắt hiện tại (TD 44% thiếu hụt macro) và bằng chứng còn hiệu lực? | [sổ tay §3](method-building-brief.md), [diagnosis](diagnosis.md) |
| So benchmark và đối chiếu bài gốc? | [benchmark r20](benchmark-r20-reference.md), [nguồn generator](generator-primary-sources.md), [papers](../../papers/README.md) |

Job/round/account đang chạy chỉ ở [continue](../operations/continue.md). Hồ sơ đã đóng:
[archive 07/11](../../archive/docs-20261107/README.md) (M→X, C10/W20/X20, probe CPU generator),
[archive 09/11](../../archive/docs-20261109/README.md) (standard/forest, KM fp32, Y50 design, launch receipts cũ),
[archive 13/11](../../archive/docs-20261113/README.md) (bài rà/khảo sát 08–11/11 dẫn tới B13–B18, đã gộp vào sổ tay).
Chuyển chỗ tài liệu không là chạy lại, sửa gate hoặc promote phương pháp.

Kết quả T3 cũ, 3 seed DAGSNet: [results-t3](../../archive/mobihet-pre-dt/results-t3.md) (lịch sử). Bảng CBB/Core cũ là đối chứng lịch sử.
