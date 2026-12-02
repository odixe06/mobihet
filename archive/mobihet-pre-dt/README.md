# Archive MobiHet trước DT

- T3/CBB: [thiết kế](method.md), [quyết định](proposal.md), [T3 R50](results-t3.md) và [bảng so sánh](comparison.md).
  [JSON nguồn](comparison.json) giữ metric và provenance.
- [Tổng hợp nghiên cứu trước DT](task_brief.md).
- [L4 có logit adjustment](../l4-la-20261124/README.md).
- [L4 bỏ logit adjustment và A1/A2/A4, 5k](../../../experiment/docs/archive/mobihet-pre-dt/README.md).
- [L4 bỏ logit adjustment, 10k](../../../experiment_10k_clients/experiments/archive/mobihet-pre-dt/README.md).

[MobiHet DT hiện hành](../../../experiment/docs/research/mobihet-dt.md).

## Screening trước DT

| câu hỏi | tài liệu chính |
|---|---|
| MobiHet bỏ LA thế nào (A3), A3m/A3x vì sao đóng? | [LA](../../docs/research/screening-la.md) |
| A1/B19 thử sửa generator theo nhầm lẫn thế nào, vì sao dừng? | [B19](../../docs/research/screening-boundary-b19.md), [sổ tay §5](../../docs/research/method-building-brief.md) |
| Nền CBB/T3 từng đề xuất gì? | [Proposal lịch sử](proposal.md) |
| Core được chọn ra sao, bank r50 thế nào? | [F50](../../docs/research/results-f50.md) |
| Lossless CDF đã chứng minh gì và bao nhiêu byte? | [L50](../../docs/research/results-l50.md) |
| Oracle/prior/Q/floor đã kết luận gì? | [results-y50](../../docs/research/results-y50.md) |
| Generator nào đã thử, vì sao đóng băng KM16? | [catalog generator](../../docs/research/generators.md) |
| Luật và kết quả sim fold val b1–b8 (KM ra đời thế nào)? | [screening-sim-foldval](../../docs/research/screening-sim-foldval.md) |
| KM full-scale r50 đạt gì? | [screening-km50](../../docs/research/screening-km50.md) |
| Codec lite6, sim b9/b10, pilot full-scale lite6? | [screening-km-lite](../../docs/research/screening-km-lite.md) |
| Đề xuất cải tiến ngoài generator, sim b11, privacy? | [catalog đề xuất](../../docs/research/improvement-proposals.md) |
| Batch theo thứ tự: B13 module, B14 uplink, B15 SAM, B16 mean-KD, B17 macro, B18 nguồn ngoài fit — FAIL gì? | [B13](../../docs/research/screening-module-b13.md), [B14](../../docs/research/screening-uplink-b14.md), [B15](../../docs/research/screening-sam-b15.md), [B16](../../docs/research/screening-mean-b16.md), [B17](../../docs/research/screening-macro-b17.md), [B18](../../docs/research/screening-source-b18.md) |
| B20 giảm compute tại xe (SH/SM/SD): luật, sim, full-scale? | [B20](../../docs/research/screening-compute-b20.md), [phụ lục luật](../../docs/research/screening-compute-b20-addendum.md) |
| B21 liều synthetic theo cỡ xe × pha lịch (T1–T5, T4F floor 48): bằng chứng cohort, arm, luật? | [B21](../../docs/research/screening-dose-b21.md) |
| Lite2 (xây lại 16/11): cắt byte bootstrap + liều 8 dòng, arm và gate sim→pilot→full? | [Lite2](../../docs/research/screening-lite2.md) |
| FB (17/11): ngân sách dòng cố định, synthetic thay dòng thật ở xe lớn để compute ≤ 1,01× FedAvg — arm, estimator, gate? | [FB](../../docs/research/screening-budget.md) |
| FB-L (18/11): chọn dòng thật theo loss cũ trong ngân sách FB, sim DAGSNet + BERT — arm, gate? | [FB-L](../../docs/research/screening-fbl.md) |
| Băng thông từng gói, codec study, combo r20/r50 (CBB vs CQ8)? | [screening-codec](../../docs/research/screening-codec.md) |
| Ở đợt chẩn đoán trước DT, TD đóng góp bao nhiêu vào thiếu hụt macro? | [sổ tay §3](../../docs/research/method-building-brief.md), [diagnosis](../../docs/research/diagnosis.md) |
| So benchmark và đối chiếu bài gốc? | [benchmark r20](../../docs/research/benchmark-r20-reference.md), [nguồn generator](../../docs/research/generator-primary-sources.md), [papers](../../papers/README.md) |
