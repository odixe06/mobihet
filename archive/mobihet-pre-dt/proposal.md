# Phương pháp được chọn — T3 (owner chốt 15/11/2026)

**Phương pháp chính = T3 = CBB + lịch liều synthetic theo cỡ xe** ([B21](../../docs/research/screening-dose-b21.md)).
Tầng theo số dòng train: S <4096, M 4096–16383, L ≥16384; số dòng/bước r1–25 / r26–50: S 64/64, M 64/32, L 48/16; floor16.
Hp thêm `synth_tier_min=[4096,16384] synth_tier_rows=[[64,64],[64,32],[48,16]] synth_late_from=25`, method `mobihet_compute`.
DAGSNet r50 đủ3seed41/42/43, macro **.90796 ± .00033** (sampleSD; [kết quả](results-t3.md)); FLOPs **4,94×F** (−19% so CBB 6,09×F); audit + luật B21 PASS cả hai seed. Chưa chốt hạng compute mới; không suy FLOPs thành wall time.
DAGSNet T3 đã đủ r50 cả3seed41/42/43: seed41 macro .907866023, seed42/43 theo `runs/b21-r50/audit.json`. BERT đủr50 cả3seed41/42/43, macro **.914770238 ± .000211920**, hạng1; DAGSNet hạng3. [8bảng/nguồn](comparison.md). Trạng thái sống tại [continue](../../docs/operations/continue.md).

**CBB nền/đối chứng = Core + generator KM16 w0 .5 + codec lite6 (Lloyd 4 lượt) + Q 8-bit (QQ8).**
Core = copula augmentation + class Q + synthetic step floor + compact bootstrap. Không input-bank, không realKD.
Cấu hình: hp KM50 + `cop_kmeans_q=int8 cop_kmeans_lite=6 q_bits=8 km_bytes=true` (`runs/codec-combo50/batch.json`, arm CBB42/CBB43).
Chi tiết thực thi ở [method](method.md) (mô tả Core; KM16/codec ở [km-lite](../../docs/research/screening-km-lite.md), [screening-codec](../../docs/research/screening-codec.md)),
cấu hình chung ở [protocol](../../docs/research/protocol.md).

Số **CBB đối chứng**, không phải T3 (TB seed42/43, audit PASS): F1 macro **.9078** (hạng 3 sau APFed .9119, CANPerFL .9088 seed 42; TB 3 seed 13/11: CBB .9078 ± .0004 với seed 41 .9077,
APFed .9130, CANPerFL .9097 — [report](../../runs/cbb-s41/report.md)), recall macro .9097, p10 .7761, low256 .8604;
**265 B/round** (13,3 KB/50 round không tính bootstrap < pFedES 0,14 MB), bootstrap unicast **1,15 MB**/xe. So KM50 codec gốc cùng seed:
Δmacro TB r46–50 −.0003 cả hai seed. Đánh đổi đã biết, owner chấp nhận: benign .8403 thấp hơn Core+QQ8 .8410
(KM16 trượt riêng guard benign vs Core −.0015 ở KM50). Đối chứng cùng codec: CQ8 = Core+QQ8 F1 .8991, 259 B/round, bootstrap ≈1,00 MB.

## Giữ và bỏ theo bằng chứng

| thành phần | quyết định | căn cứ |
|---|---|---|
| Copula theo lớp, sinh tại xe | giữ | tri thức toàn mạng cho xe ít mẫu/lớp vắng; bỏ synthetic ở xe đủ dòng hại đơn điệu (sim b1) |
| Q theo true class, đo trên dòng thật | giữ | **ablation r50 `needed`** (bỏ Q: accuracy −.0038 cả hai seed, benign −.010) — [Y50](../../docs/research/results-y50.md); Q từ synthetic FAIL (b10) |
| Synthetic step floor | giữ | **ablation r50 `needed`** (bỏ floor: p10 −.016/−.018, low256 −.028, absent −.09/−.11) — [Y50](../../docs/research/results-y50.md) |
| Compact bootstrap + lossless CDF | giữ | [F50](../../docs/research/results-f50.md), [L50](../../docs/research/results-l50.md) |
| Generator KM16 w0 .5 | **giữ** (owner 10/11) | [km50](../../docs/research/screening-km50.md): r50 +.0085/+.0086 macro vs Core; FAIL riêng guard benign (owner chấp nhận) |
| Codec KM lite6 (Lloyd 4 lượt) | **giữ** | LT6S43 PASS r20; combo CBB PASS r50 cả hai seed — [screening-codec](../../docs/research/screening-codec.md) |
| Q 8-bit (QQ8) | **giữ** | PASS r20 + r50 (CBB, CQ8 cả hai seed); Q 4-bit FAIL (low256 −.0104) |
| Bỏ Lloyd (LY0) trong combo | bỏ | CBA r20 FAIL cả hai seed (benign) |
| Input-bank | bỏ | lợi r20 mất ở r50, trượt luật cả hai seed — [F50](../../docs/research/results-f50.md) |
| realKD (cả NCKD/gate) | bỏ | đánh đổi timeDelay/lớp vắng |
| Prior shift lúc train | bỏ | [Y50](../../docs/research/results-y50.md) FAIL r20 cả hai seed |
| Oracle | chỉ chẩn đoán | dùng pool dòng thật |
| Generator khác (standard, forest, pair, EM, K32…) | bỏ, đóng băng | [catalog](../../docs/research/generators.md) |

## Giao tiếp và ràng buộc

Chỉ thống kê gộp và xác suất 16 lớp, không model/gradient/BN/dòng dữ liệu. Server dùng tổng trên mọi xe; client tự sinh dữ liệu
và giữ model riêng. Schema cho phép khác kiến trúc (sim b4 trộn W1/W0.25 không sụp) nhưng **chưa chạy model trộn ở full-scale**.
Không tuyên bố đã triển khai secure aggregation hoặc DP; moment theo ô nhỏ của từng xe không riêng tư nếu thiếu SecAgg
(owner 09/11 hoãn, phân tích ở [catalog đề xuất](../../docs/research/improvement-proposals.md)). Byte phải tính cả bootstrap và hai chiều.
Số canonical: [F50/Core](../../docs/research/results-f50.md), [L50/lossless](../../docs/research/results-l50.md), [km-lite](../../docs/research/screening-km-lite.md).

## Phần chưa được chứng minh

- T3 DAGSNet và CBB đối chứng đều có3seed; không suy significance chỉ từ số seed. BERT đã đủr50/3seed và audit CM+statehai rank; vẫn chưa có fullpredictionreplay.
- Cải tiến cũ: PH, EMA, QK, QT2 **FAIL sim b11**, floor/rows/gộp phiên **FAIL sim b12** (2 seed) — [catalog đề xuất](../../docs/research/improvement-proposals.md).
  Owner phiên mới 10/11 mở nghiên cứu module/compute, performance trước, đa kiến trúc, chỉ DAGSNet trong experiment;
  [b13](../../docs/research/screening-module-b13.md) đã đủr20/audit12run, **SQ/RK/SK/JS/LS FAIL cả2seed theo gate**, không lên pilot. Chưa đổi phương pháp chính.
  [B14](../../docs/research/screening-uplink-b14.md) đủr20/audit8run + actual wire PASS, **MX/GP/LG FAIL cả2seed**; không pilot/tune.
  [B15](../../docs/research/screening-sam-b15.md): SAM FAIL cả2seed, không pilot/tune; CBB giữnguyên.
  [Audit lịch sử](../docs-20261113/research/history-audit-20261111.md) phân biệt P20mean-target/V20temporal với hướng mới.
  [B16](../../docs/research/screening-mean-b16.md) đủ20r/audit6runPASS nhưng MK/HK FAIL cả2seed; không pilot/tune.
  [Temporalprobe](../docs-20261113/research/crossfit-feasibility-20261111.md) đã có count/support/prior, chưa scorequality hoặc utility.
- Mô hình trộn full-scale, dropout/contact, SecAgg/DP, đầu độc: chưa kiểm.

Owner11/11 ưu tiênmacro, guardphụreport-only; chỉtrao thống kê/xác suất, không realrow.
[Review](../docs-20261113/research/macro-first-review-20261111.md), [B17](../../docs/research/screening-macro-b17.md):6/6r20auditPASS nhưng P/NR FAILmacro cả2seed;
khôngpilot/tune/extend, chưapromote. [Qualitydiagnostic](../docs-20261113/research/crossfit-feasibility-20261111.md) mới làhardCMtrain/val, chưautilityproof.

Trạng thái công việc chỉ ở [continue](../../docs/operations/continue.md).
