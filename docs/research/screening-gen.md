# GEN — bộ sinh synthetic rẻ hơn cho MobiHet (khóa 30/11/2026, trước khi chạy sim)

Nền = MobiHet (L4 bỏ LA, `MOBIHET_HP`, [experiment MobiHet](../../../experiment/docs/archive/mobihet-pre-dt/mobihet.md)). Owner 30/11: giảm compute
của quy trình sinh synthetic mà không đổi ranking performance ở repo experiment 5k; thử nhiều arm, DAGSNet + TabM/SAE/MLP, seed 42.
Có thể thêm arm sinh theo lớp cần thiết, **mỗi kỹ thuật một arm** để đo riêng tác động.
Code: `../experiment/methods/mobihet_gen.py` (knob mặc định = `mobihet_l4` bit-exact), test `../experiment/tests/test_mobihet_gen.py`,
sim `../experiment/scripts/run_sim_gen.py`, đếm FLOP `runs/compute-gen-20261130/count.sh`.

## Bằng chứng → cơ chế → lợi kỳ vọng → dấu hiệu bác bỏ

- **Bằng chứng** ([compute experiment](../../../experiment/docs/research/compute.md)): sinh synthetic tốn ≈ 3,65 TFLOP (panel 200,
  50 round), như nhau mọi backbone vì không phụ thuộc model. DAGSNet/BERT/CNN-BiGRU ≈ 0,1 % tổng; TabM 1,051×, MLP 1,276×,
  SAE 1,469× FedAvg (hạng compute 7, 10, 11). Bỏ phần sinh ⇒ ước ≈ 0,92–0,94× cho cả ba.
- **Cơ chế:** `_km_synth` (lớp → cụm KM → `z = μ + L ε` → nghịch đảo CDF biên) **không phụ thuộc xe**: mọi xe rút i.i.d. từ cùng
  hỗn hợp toàn cục. MobiHet rút mới ở **mỗi step grouped, cho cả `Gfix` xe của group** (kể cả xe padding và xe đã hết step) ở
  liều rộng nhất round (64), rồi `compact` mới cắt về liều của group. Test 20 xe: rút 11.001.856 dòng/2 round trong khi chỉ
  122.080 dòng được train.
- **Lợi kỳ vọng:** `demand` giữ đúng phân phối và mẫu nhãn, chỉ bỏ dòng không dùng ⇒ performance trong nhiễu. Pool một lần ⇒
  chi phí sinh ≈ 0; rủi ro = mất đa dạng (mỗi xe thấy cùng tập hữu hạn qua 50 round). H1/H2 không đổi compute; kỳ vọng chỉ
  vài phần nghìn ở lớp khó/vắng.
- **Bác bỏ:** arm compute có macro sim kém C0 quá ngưỡng dưới; pool nhỏ kém hơn pool lớn đơn điệu (mất đa dạng là thật).
  H1/H2 không tăng macro TB ⇒ đóng (họ gần đó đã đóng: gap-fill −.0045, bỏ synthetic theo lớp, tăng trọng số synthetic).

## Arm (`gen_*` trên `MOBIHET_HP` + `seed=42`)

| arm | knob | thay đổi | dòng sinh |
|---|---|---|---|
| C0 | — | MobiHet | mỗi step × `Gfix` × 64 |
| D | `gen_mode=demand` | chỉ rút dòng nằm trong mask `keep` của loss (xe active, liều của nó, xoay 8 dòng) | = dòng synthetic train |
| P16 / P64 / P256 | `gen_mode=pool gen_pool=16/64/256` | pool chung 256 / 1.024 / 4.096 dòng (đều lớp), rút **một lần** trước train r1; mỗi step lấy ngẫu nhiên có hoàn lại trong pool theo nhãn | K × pool, một lần |
| P1024 | `gen_mode=pool gen_pool=1024` | pool 16.384 dòng, chỉ sim local (thêm 30/11 sau khi đo compute: cỡ pool gần như không đổi FLOP) | K × pool, một lần |
| P64R10 | `gen_mode=pool gen_pool=64 gen_refresh=10` | như P64, rút lại pool mỗi 10 round | K × 1.024 × ⌈R/10⌉ |
| H1 | `gen_label=hard` | bộ sinh C0; từ r2 nhãn synthetic rút theo `w = .5/16 + .5·d/Σd`, `d_c = 1 − Q[c,c]` (toàn mạng) | như C0 |
| H2 | `gen_label=absent` | bộ sinh C0; mỗi xe `w = .5/16 + .5·[n_kc = 0]/#vắng` (count của chính xe, không gửi gì); xe đủ lớp giữ cân bằng | như C0 |

- Pool chung (owner 30/11): mọi xe giữ **cùng** pool (generator không phụ thuộc rank, seed `seed·1013 + 7·epoch`), nhưng compute
  tính **như mỗi xe tự rút pool**: K × chi phí một pool. Bộ nhớ trên xe: P64 1.024 × 77 fp16 ≈ 158 KB.
- Không đổi byte, bootstrap, Q, loss, ngân sách dòng thật/synthetic; chỉ đổi nguồn dòng synthetic (D, P) hoặc nhãn (H).
- Không dò thêm HP. Ngưỡng/size pool khóa ở bảng trên.

## Luật khóa

**Compute** (harness chung `scripts/compute/total_compute.py count`, panel 200, r1 + 49 × r2, `--compile` eager count):
TabM/SAE/MLP đếm local. Pool: cộng (K − 1) × chi phí một pool đo được (pool chung đếm K lần); refresh cộng số lần rút lại.
DAGSNet: chi phí sinh như nhau mọi backbone ⇒ tổng = trace MobiHet − phần sinh tiết kiệm (đo trên backbone nhỏ).

**Sim** (`run_sim_gen.py`): 200 xe fold train → fold val (pick seed 7), r20 cosine20, compiled, seed 42.
Δ = macro pooled fold val **TB r16–20** của arm − C0 cùng backbone. Mọi số khác (r20, p10, lớp, absent) report-only.
- Arm compute (D, P*) **PASS** ⇔ Δ ≥ −.002 ở cả TabM, SAE, MLP **và** Δ ≥ −.001 ở DAGSNet.
  Chạy TabM/SAE/MLP mọi arm trước; DAGSNet chạy C0 + các arm compute PASS ba backbone nhỏ + H PASS.
- Chọn arm compute PASS có compute thấp nhất; chênh compute < 0,5 % ⇒ chọn Δ TB trung bình 4 backbone cao hơn.
- H1/H2 **PASS** ⇔ Δ TB trung bình 4 backbone ≥ +.001 **và** không backbone nào < −.002. PASS ⇒ ghép với arm compute đã chọn
  ở bậc full (một ứng viên ghép, không thêm arm).

**Full-scale** (Kaggle 2×T4, 5.343 xe, R50 cosine50, seed 42, cùng builder `build_l4_fl.py` + method `mobihet_gen`): ứng viên
chọn trên DAGSNet, TabM, SAE, MLP. Audit artifact như MobiHet (round 1..50, hp/source, 10 metric từ CM, byte).
Ranking (owner 30/11, sửa lời trước đó, không thay hàng nào trong bảng): hạng hiện tại của MobiHet = vị trí của macro-F1 TB 3 seed
trong 15 phương pháp FL ở `experiments/<kịch bản>/results.csv` (DAGSNet #2, TabM #4, SAE #6, MLP #3). Ứng viên seed 42 đặt vào
cùng bảng, so với TB 3 seed của **14 phương pháp khác** (bỏ hàng MobiHet). **PASS ⇔ hạng ứng viên = hạng MobiHet hiện tại**
(cao hơn cũng nhận) ở cả 4 kịch bản. Nếu ứng viên cách phương pháp **ngay trên hoặc ngay dưới** < .001 (owner 30/11, sửa từ .01)
⇒ chạy thêm seed 43 để xem độ ổn định; khi đó xét lại bằng TB s42/s43 của ứng viên (giả định, báo owner).
Không thay hàng MobiHet chính thức trước khi owner duyệt.

**Owner 30/11 (sau khi khóa):** model nhỏ chạy sim r50 cosine50 (DAGSNet giữ r20; luật Δ dùng TB 5 round cuối của sim, tức r46–50
cho model nhỏ). Push full-scale ngay cho mọi arm, không chờ sim: 29 kernel = TabM/SAE/MLP × {C0, D, P16, P64, P256, P64R10, H1, H2}
+ DAGSNet × {D, P64, P256, H1, H2}; control DAGSNet = MobiHet s42 đã có, C0 model nhỏ chạy lại để đo nhiễu phiên. Sim local và
luật full-scale vẫn như trên. Mục tiêu owner: giảm cost, performance tăng hoặc chênh ít, không tụt ranking, phải ổn trên model nhỏ.

## Kết quả

### Compute (30/11, `runs/compute-gen-20261130/report.py` → `report.json`, panel 200, 50 round, × FedAvg cùng backbone)

C0 tái lập đúng bảng MobiHet (TabM 29,837 / SAE 10,072 / MLP 13,423 TFLOP). Chi phí một dòng sinh c = 13.013 FLOP
(đo bằng r2 C0 − r2 D chia hiệu số dòng sinh: 5.611.520 vs 520.432 dòng/round trên panel). Hạng = trong 15 phương pháp FL.

| arm | TabM | SAE | MLP |
|---|---|---|---|
| C0 = MobiHet, H1, H2 | 1,051× (#6) | 1,469× (#10) | 1,276× (#9) |
| D | 0,935× (#2) | 0,986× (#2) | 0,961× (#2) |
| P16 / P64 / P256 / P64R10 | 0,923× (#2) | 0,937–0,938× (#2) | 0,929–0,930× (#2) |

DAGSNet: phần sinh ≈ 3,3 TFLOP trên ≈ 3.538 ⇒ 0,917× → ≈ 0,916× ở mọi arm D/P (không đổi hạng). Trace đếm trước khi sửa log
`gen_rows` của pool (chỉ log, không đổi FLOP).

### Sim local (30/11, `runs/sim-gen/<bb>-<arm>-s42-r50/`, 200 xe fold val, r50 cosine50, dừng 21:11 theo owner)

Δ macro TB r46–50 so với C0 cùng backbone (C0: SAE .70376, MLP .87921). TabM và DAGSNet chưa chạy sim; MLP H1/H2 chưa chạy (H1 dừng r6).

| arm | SAE | MLP | luật sim (≥ −.002) |
|---|---:|---:|---|
| D | +.0004 | −.0000 | PASS (2/3 backbone, thiếu TabM) |
| P16 | +.0002 | −.0118 | FAIL |
| P64 | −.0011 | −.0068 | FAIL |
| P256 | −.0017 | −.0028 | FAIL |
| P1024 | +.0035 | −.0025 | FAIL |
| P64R10 | −.0011 | −.0039 | FAIL |
| H1 | −.0023 | — | FAIL (SAE) |
| H2 | −.0036 | — | FAIL (SAE) |

Đọc: D giữ đúng phân phối nên trùng C0 trong nhiễu. Pool mất đa dạng thật trên MLP, hại đơn điệu theo cỡ pool (P16 −.012 → P1024 −.0025);
SAE nhiễu hơn nên không phân biệt. H1/H2 hại SAE, đúng dự báo của họ đã đóng.

### Full-scale s42 (wave 1 + 2, audit 01/12: 17/17 PASS r50; `runs/gen-full/pulls/`, `rank.py` → `rank.json`)

Macro r50 s42, hạng = vị trí trong TB 3 seed của 14 phương pháp khác. Δ C0 = so với C0 cùng phiên (TabM/SAE/MLP chạy lại wave 2;
DAGSNet = MobiHet s42 .905340 trong bảng experiment). Khoảng cách = tới phương pháp ngay trên / ngay dưới.

| kịch bản | arm | macro s42 | Δ C0 | hạng / MobiHet | trên / dưới | compute | verdict |
|---|---|---:|---:|---|---|---:|---|
| DAGSNet | D | .905381 | +.0000 | 2 / 2 | .0076 / .0006 | ≈0,916× | NEEDS_S43 |
| DAGSNet | H1 | .905976 | +.0006 | 2 / 2 | .0070 / .0012 | 0,917× | PASS |
| DAGSNet | H2 | .904629 | −.0007 | 3 / 2 | .0002 / .0042 | 0,917× | NEEDS_S43 |
| DAGSNet | P256 | .891430 | **−.0139** | 6 / 2 | — | ≈0,916× | FAIL |
| DAGSNet | P64 | .881421 | **−.0239** | 8 / 2 | — | ≈0,916× | FAIL |
| TabM | C0 | .841645 | — | 4 / 4 | .0030 / .0114 | 1,051× | (đối chứng) |
| TabM | D | .841482 | −.0002 | 4 / 4 | .0031 / .0113 | 0,935× | PASS |
| TabM | P64 | .837288 | −.0044 | 4 / 4 | .0073 / .0071 | 0,923× | PASS |
| SAE | C0 | .720833 | — | 7 / 6 | .00001 / .0010 | 1,469× | (đối chứng) |
| SAE | D | .721357 | +.0005 | 6 / 6 | .0076 / .0005 | 0,986× | NEEDS_S43 |
| SAE | P64 | .719287 | −.0015 | 8 / 6 | — | 0,937× | FAIL |
| SAE | P256 | .719253 | −.0016 | 8 / 6 | — | 0,938× | FAIL |
| SAE | P64R10 | .719740 | −.0011 | 8 / 6 | — | 0,938× | FAIL |
| MLP | C0 | .876418 | — | 3 / 3 | .0012 / .0049 | 1,276× | (đối chứng) |
| MLP | D | .876507 | +.0001 | 3 / 3 | .0011 / .0050 | 0,961× | PASS |
| MLP | P256 | .872343 | −.0041 | 3 / 3 | .0052 / .0008 | 0,930× | NEEDS_S43 |
| MLP | H1 | .876983 | +.0006 | 3 / 3 | .0006 / .0054 | 1,276× | NEEDS_S43 |

Exact ref từng hàng: `rank.json`. Wave 1 = pool `~/.kaggle/accounts` (`<model>-mhgen-<arm>-s42`), wave 2 = account veremi, slug riêng
(`plan2.json`); 22 kernel wave 1 và 12 hàng wave 2 chưa push không chạy (owner cancel/dừng 30/11).

Đọc:
- **Pool đóng.** DAGSNet mất −.014 (P256) và −.024 (P64), tụt 4–6 hạng; SAE P* tụt 2 hạng. Sim model nhỏ (MLP −.003…−.007) báo đúng
  chiều nhưng **đánh giá thấp** thiệt hại trên DAGSNet. Pool lớn ít hại hơn ⇒ mất đa dạng là thật (dấu hiệu bác bỏ ở trên đã xảy ra).
- **H1/H2 đóng theo luật sim** (SAE −.0023/−.0036 < −.002). Full s42 không đổi điều đó: H1 +.0006 ở DAGSNet/MLP, H2 −.0007; không
  arm H nào đạt +.001 TB và H không giảm compute.
- **D giữ hiệu năng ở cả 4 backbone** (Δ C0 −.0002…+.0005, trong nhiễu phiên) và giữ hạng; TabM/MLP PASS, SAE/DAGSNet NEEDS_S43 vì
  sát phương pháp ngay dưới (.0005/.0006). Ngay C0 SAE chạy lại cũng chỉ đạt hạng 7 (dưới .00001) ⇒ ranh hạng SAE nằm trong nhiễu seed,
  cần TB s42/s43.
- D là sàn FLOP của bộ sinh hiện tại: chi phí sinh = số dòng × c (13.013 FLOP/dòng, 91 % là `L @ ε` 77×77). Sinh mỗi step, mỗi round
  hay một lần cho cả 50 round đều cùng FLOP nếu mỗi dòng train là một dòng mới; chỉ giảm được khi dùng lại dòng (pool, đã FAIL) hoặc
  giảm chi phí mỗi dòng (đổi phân phối, chưa thử). Phần sinh của D chỉ còn 0,34 TFLOP/50 round trên panel (TabM 1,2 %, MLP 3,3 %,
  SAE 5 % tổng); hạng compute 2 không đổi kể cả khi bỏ hẳn phần sinh (pool 0,923–0,938× vẫn hạng 2).

### Kết luận tạm (01/12/2026)

Ứng viên duy nhất còn mở: **D**. Việc còn lại theo luật khóa: seed 43 của D cho SAE và DAGSNet (xét TB s42/s43), rồi owner duyệt có
thay `MOBIHET_HP` bằng D hay không. Pool (P16/P64/P256/P64R10/P1024) và H1/H2 đóng; không chạy 12 hàng còn lại của `plan2.json`
trừ khi owner yêu cầu.

## Bậc 2 — rẻ hơn mỗi dòng và tái dùng dòng (khóa 01/12/2026, code + test xong, chưa chạy)

Owner 01/12: sinh một lần hay nhiều lần không khác nhau nếu cùng số dòng; thử (a) giảm chi phí mỗi dòng, (b) sinh lại mỗi 2–3 round
(vẫn theo nhu cầu), (c) ngưỡng quyết định khi nào sinh mới. Nền = D. Code `../experiment/methods/mobihet_gen.py` (`gen_row`, `gen_rank`,
`gen_reuse`, `gen_reuse_tau`; bản trước khi sửa `runs/gen-full/mobihet_gen-wave12.py`, SHA `b06aaeec…`), test
`tests/test_mobihet_gen.py` 7/7 PASS (mặc định vẫn bit-exact MobiHet).

**Bằng chứng → cơ chế → lợi → bác bỏ.** Chi phí một dòng D = 13.013 FLOP, trong đó `L @ ε` 77×77 = 11.858 (91 %). Phần sinh của D
= 0,339 TFLOP/50 round (panel 200). (a) Dùng cấu trúc tam giác của L (chính xác) hoặc xấp xỉ covariance từng cụm; (b) mỗi dòng train
nhiều round. Rủi ro đã biết: b6/b7 (thời Core, DAGSNet) — lợi của KM nằm ở **tương quan riêng từng cụm**; top-R 8/16/32/48 chỉ giữ
10/20/47/73 % lợi, diag 17 % ([sim fold val](screening-sim-foldval.md)). Pool (dùng lại dòng) hại DAGSNet nặng hơn sim model
nhỏ dự báo. Bác bỏ: arm xấp xỉ/tái dùng có Δ < ngưỡng; DT lệch D ngoài nhiễu ⇒ lỗi code.

| arm | knob (trên D) | thay đổi | c/dòng (đếm) | TabM / SAE / MLP × FedAvg |
|---|---|---|---:|---|
| D | — | đối chứng | 13.013 | 0,935 / 0,986 / 0,961 |
| DT | `gen_row=tri` | chỉ 28 khối 11×11 dưới đường chéo của L; cùng ε, cùng phân phối (lệch \|dx\| ≤ 5e-6) | 8.162 | 0,930 / 0,967 / 0,949 |
| LR32 / LR8 | `gen_row=lr gen_rank=32/8` | Σ ≈ A Aᵀ + diag(d²), A = top-r vector riêng × √λ, giữ đúng phương sai biên | 6.237 / 2.541 | 0,928 / 0,960 / 0,944 · 0,925 / 0,946 / 0,935 |
| DG | `gen_row=diag` | chỉ phương sai (bỏ tương quan trong cụm) | 1.232 | 0,924 / 0,941 / 0,932 |
| DR2 / DR3 | `gen_reuse=2/3` | xe giữ dòng của chính nó (cùng step, vị trí, nhãn), sinh mới mỗi 2/3 round | 13.013 / R (tính) | 0,929 / 0,961 / 0,945 · 0,927 / 0,953 / 0,940 |
| DA | `gen_reuse=4 gen_reuse_tau=τ` | ngưỡng: xe sinh mới khi loss synthetic trên dòng cũ < τ × loss round sinh, hoặc dòng đủ 4 round | — | chờ τ |

- A, d suy từ generator chung một lần (việc của server như L; đếm một lần); byte giữ như L (cận trên). c/dòng **đếm 01/12** bằng harness (mlp, panel 200, r2;
  `runs/gen-row/cost.py` → `cost.json`), khớp ước tay; eigh của LR chạy một lần (≈ 0,4 GFLOP) không vào bảng. Dòng D mỗi round không
  đổi (r1 = r2 = 520.432) ⇒ cache step của DR dùng lại đúng vị trí. Dòng giữ lại nằm trên GPU train
  (≈ 1 GB/rank ở full-scale fp16), không vào state resume: phiên nối sinh lại.
- **Ngưỡng DA chưa khóa τ.** Test 01/12: tỉ lệ loss synthetic r2/r1 = 0,196 vì r1 train synthetic bằng CE nhãn cứng (chưa có Q), từ
  r2 bằng KL tới Q ⇒ tín hiệu chỉ so được trong cùng chế độ loss. Khóa τ (và có ép làm mới sau r1 hay không) từ đường `syn_loss` /
  `syn_loss_ratio` của DR2/DR3 sim (tín hiệu train, không dùng val/test), trước khi chạy DA.

**Luật** (như bậc 1, so với D cùng backbone): sim local r50 cosine50, 200 xe fold val, seed 42; Δ = macro TB r46–50 arm − D.
- Arm PASS sim ⇔ Δ ≥ −.002 ở TabM, SAE, MLP. Arm PASS sim lên full-scale 4 kịch bản (DAGSNet bắt buộc full vì sim model nhỏ đánh giá
  thấp thiệt hại của việc giảm đa dạng/tương quan). Full PASS ⇔ luật hạng của bậc 1; NEEDS_S43 như bậc 1.
- Chọn arm full PASS có compute thấp nhất; chênh < 0,5 % ⇒ Δ TB 4 backbone cao hơn. DT (chính xác) có thể ghép với một arm DR sau đó
  (một ứng viên ghép, không thêm arm).

### Bậc 2 — sim local (01/12, `runs/sim-gen/<bb>-<arm>-s42-r50/`, `runs/gen-row/sim_verdict.py` → `sim-verdict.json`)

Δ macro TB r46–50 vs D cùng backbone (D: TabM .84242, SAE .70413, MLP .87919). Dòng sinh = tổng 50 round / D.

| arm | TabM | SAE | MLP | dòng sinh | luật (≥ −.002) |
|---|---:|---:|---:|---:|---|
| DT | +.0003 | −.0005 | −.0002 | 1 | PASS |
| DR2 | +.0002 | −.0008 | −.0001 | 0,50 | PASS |
| DR3 | −.0005 | −.0009 | −.0010 | 0,34 | PASS |
| DR5 | −.0015 | −.0006 | −.0004 | 0,20 | PASS |
| DR10 | −.0012 | −.0009 | −.0008 | 0,10 | PASS |
| LR32 | −.0001 | −.0009 | −.0010 | 1 | PASS |
| LR8 | −.0019 | +.0011 | **−.0024** | 1 | FAIL |
| DG | −.0053 | +.0002 | **−.0070** | 1 | FAIL |

Đọc:
- DT trùng D trong nhiễu (đúng dự báo: cùng phân phối). Xấp xỉ covariance hại đơn điệu theo rank (LR32 → LR8 → DG), khớp b6/b7:
  tương quan riêng từng cụm có giá trị; SAE nhiễu không phân biệt. LR8/DG đóng.
- Tái dùng dòng của chính xe tới 10 round vẫn không hại model nhỏ quá ngưỡng (DR2…DR10 −.0015…+.0002, không đơn điệu ⇒ sim model nhỏ
  không phân biệt trần). Khác pool P64R10 (chung mọi xe, MLP −.0039): dòng riêng từng xe đa dạng hơn hẳn. `gen_miss` = 0 mọi run.
  Compute ước: DR5 0,925 / 0,946 / 0,935, DR10 0,924 / 0,941 / 0,932 (TabM / SAE / MLP).
- **Tín hiệu ngưỡng DA không dùng được:** tỉ lệ loss synthetic trên dòng tái dùng / round sinh = 0,93–1,22 từ r4 và ≈ 1,00 cuối run
  (TabM/SAE/MLP, DR2/DR3). Loss KL tới Q không giảm khi xe gặp lại dòng cũ (Q đổi mỗi round, không có dấu hiệu "thuộc" dòng); chỉ
  r1→r2 rơi 0,04–0,17 vì đổi CE → KL. Ngưỡng τ < 1 gần như không kích hoạt ⇒ DA suy biến thành "tái dùng tới trần". Thay bằng đo trần:
  sim **DR5, DR10** (thêm 01/12, cùng luật) để biết tái dùng dài bao nhiêu thì bắt đầu hại; DAGSNet vẫn phải full-scale (pool cho thấy
  dùng lại dòng hại DAGSNet nặng hơn model nhỏ).
- Full-scale: DT/DR2/DR3 (wave 3) + LR32 (wave 4) + DR5/DR10 (wave 5) × 4 kịch bản; D s43 SAE/DAGSNet. DAGSNet quyết định trần tái dùng.

### Bậc 2 — full-scale (wave 3–5, audit 01/12 22:50: 65/65 ref thu xong, mọi hàng PASS r50; `runs/gen-full/pulls/`)

Macro r50. Δ D = arm − D s42 cùng backbone (D: DAGSNet .905381, TabM .841482, SAE .721357, MLP .876507). Hạng như bậc 1 (TB 3 seed
của 14 phương pháp khác). `rank.py` chưa tách seed: hàng D đọc TB s42/s43 (script phiên 01/12 tối, cùng luật).

| arm | DAGSNet | TabM | SAE | MLP | hạng DAGSNet / TabM / SAE / MLP | compute TabM / SAE / MLP | verdict |
|---|---:|---:|---:|---:|---|---|---|
| D s42 / s43 / TB | .905381 / .905842 / **.905612** | .841482 | .721357 / .735193 / **.728275** | .876507 | 2 / 4 / 6 / 3 | 0,935 / 0,986 / 0,961 | **PASS** (TB s42/s43) |
| DT | −.0001 | −.0000 | −.0000 | −.0001 | 2 / 4 / 6 / 3 | 0,930 / 0,967 / 0,949 | NEEDS_S43 (DAGSNet dưới .0005, SAE .0005) |
| LR32 | −.0002 | +.0003 | −.0010 | −.0003 | 2 / 4 / **7** / 3 | 0,928 / 0,960 / 0,944 | NEEDS_S43 (SAE sát fedprox .0005) |
| DR2 | **−.0019** | −.0001 | −.0002 | −.0003 | **3** / 4 / 6 / 3 | 0,929 / 0,961 / 0,945 | FAIL (DAGSNet) |
| DR3 | **−.0036** | +.0001 | −.0002 | −.0005 | **3** / 4 / 6 / 3 | 0,927 / 0,953 / 0,940 | FAIL |
| DR5 | **−.0062** | −.0000 | −.0002 | −.0006 | **5** / 4 / 6 / 3 | 0,925 / 0,946 / 0,935 | FAIL |
| DR10 | **−.0090** | −.0002 | −.0004 | −.0014 | **6** / 4 / 6 / 3 | 0,924 / 0,941 / 0,932 | FAIL |

Exact ref: `gen-audit.json` từng pull (DAGSNet DT `minhtran0601/saffron-isle/1`, LR32 `outlookcheck/lilac-tarn/1`, DR2
`nguyenminhtran060113/cinder-fjell/1`, DR3 `minhtrit06/marble-heath/1`, DR5 `telannass/aspen-quay/1`, DR10 `takids1909/dusk-meridian/1`,
D s43 `khanhmay0304/violet-gorge/1`; SAE D s43 `yellowbalm/hollow-pine/1`). Byte/xe không đổi (≈ 0,354–0,363 MB mọi arm).
DAGSNet: compute ≈ 0,916× mọi arm (phần sinh ≈ 0,1 %), wall time 6,4–6,8 h không đổi theo arm.

Đọc:
- **D s43 so cặp với MobiHet s43:** DAGSNet −.0001, SAE +.0003 ⇒ D = MobiHet trong nhiễu ở cả 2 seed. TB s42/s43 giữ hạng 2 (DAGSNet,
  dưới fedavg .0008) và 6 (SAE, trên fedprox .0074) ⇒ **D PASS cả 4 kịch bản**. Phương sai seed SAE lớn (.721 → .735) ⇒ ranh hạng SAE
  của mọi arm s42 nằm trong nhiễu seed; C0 SAE/MLP chạy lại trùng bit MobiHet s42 (.720833/.876418) ⇒ so cặp cùng seed đáng tin hơn hạng s42.
- **DT = D** (Δ ≤ .0001 ở 4 backbone), đúng dự báo (cùng phân phối, cùng ε). Rẻ hơn D 1,9 % SAE / 1,2 % MLP / 0,5 % TabM, chính xác.
  Chỉ còn NEEDS_S43 vì D s42 vốn sát ranh; theo luật cần s43 SAE + DAGSNet.
- **LR32** rẻ hơn DT thêm 0,2–0,7 % nhưng là xấp xỉ: SAE −.0010 (sim −.0009), MLP −.0003 (sim −.0010), rơi hạng 7 SAE ở s42.
- **Tái dùng dòng (DR) đóng:** DAGSNet hại **đơn điệu** theo số round tái dùng (−.0019 → −.0090), tụt 1–4 hạng; model nhỏ gần như không
  thấy (≤ −.0014). Sim model nhỏ lại báo PASS cả 4 ⇒ lần thứ hai (sau pool) sim TabM/SAE/MLP đánh giá thấp thiệt hại giảm đa dạng
  trên DAGSNet. Ghép DT + DR không còn ý nghĩa.

### Kết luận tạm bậc 2 (01/12/2026 tối)

Ứng viên: **D** (PASS 4/4) và **DT** (= D, rẻ hơn, chờ s43 SAE + DAGSNet). LR32 chỉ đáng xét nếu s43 SAE đủ; lợi compute so với DT
≤ 0,7 % nhưng có mất nhỏ nhất quán ⇒ khuyến nghị DT. DR*, LR8, DG, pool, H1/H2 đóng.

### DT trên mô hình khác (owner 01/12/2026 tối, đang chạy)

Owner: thử DT trên CNN-BiGRU-Attention và FeatureBERT, **mỗi mô hình s42 + s43** để xem độ lệch giữa seed. Đọc: Δ cùng seed so với
MobiHet (`experiments/<kịch bản>/results.csv`, s42/s43), hạng của TB s42/s43 trong 14 phương pháp khác (luật hạng bậc 1), và
|s42 − s43| của DT so với của MobiHet. Compute: phần sinh của hai backbone này ≈ 0,1 % tổng (như DAGSNet) ⇒ DT không đổi hạng compute;
đây là kiểm chứng giữ hiệu năng, không phải kiểm chứng giảm compute. BERT chạy trên snapshot đóng băng (`mobihet_gen` kế thừa
`mobihet_budget` ở đó; test `tests/test_mobihet_gen_bert.py` ALL PASS). Ref: [bàn giao](../operations/continue.md).

### DT s43 + CNN-BiGRU (audit 02/12/2026 08:25, 4/4 PASS r50, `runs/gen-full/pulls/`)

Ref: DAGSNet DT s43 `minhtrit06/quartz-fjord/1`, SAE DT s43 `yellowbalm/tundra-lumen/1`, CNN-BiGRU DT s42 `trietbackup/birch-sundial/1`,
s43 `tamnp2807/cobalt-meadow/1`. TB seed + hạng: `runs/gen-full/rank_seed.py` (cùng luật hạng bậc 1).

| kịch bản | DT s42 / s43 / TB | MobiHet s42 / s43 | Δ cùng seed | hạng TB (ranh trên / dưới) | verdict |
|---|---|---|---|---|---|
| DAGSNet | .905280 / .905834 / .905557 | .905340 / .905904 | −.0001 / −.0001 | 2 (−.0074 / +.0008) | **PASS** (TB) |
| SAE | .721347 / .735047 / .728197 | .720833 / .734941 | +.0005 / +.0001 | 6 (−.0008 / +.0074) | **PASS** (TB) |
| CNN-BiGRU | .864702 / .862541 / .863621 | .864562 / .862582 | +.0001 / −.0000 | 3 (−.014 / +.021) | **PASS** |

- **DT PASS 4/4 kịch bản chính** (TabM/MLP s42 PASS từ trước) ⇒ ứng viên thay D, rẻ hơn 0,5–1,9 %, cùng phân phối.
- CNN-BiGRU: |s42 − s43| DT .0022 ≈ MobiHet .0020; Δ cùng seed ≤ .0001 ⇒ DT không thêm phương sai seed.
- FeatureBERT (`thuyanh316/dorado-thicket` s42, `khunglongtrex/ember-coulee` s43) còn RUNNING 02/12 08:25.

**Owner 02/12/2026: chọn DT (`gen_mode=demand gen_row=tri`) là phương án chính (MobiHet DT).** Bước kế: ablation trên MobiHet DT
(đề xuất, chờ owner duyệt arm); communication tạm chốt theo nén (codec).

### MobiHet DT R50 — ảnh chụp 02/12/2026 12:27

18/27 ô DT đã audit PASS. Bảng ghi trung bình macro-F1 trên các seed có kết quả.

| Kịch bản | Seed | Macro-F1 R50 |
|---|---|---:|
| DAGSNet | 42, 43 | 0,905557 |
| TabM | 41, 42, 43 | 0,837260 |
| SAE | 41, 42, 43 | 0,728370 |
| MLP | 41, 42, 43 | 0,875906 |
| CNN-BiGRU | 42, 43 | 0,863621 |
| FeatureBERT | 42, 43 | 0,912697 |
| Mixed case2 | 41, 42, 43 | 0,858007 |

FeatureBERT s42 đạt R50 ngay phiên 1 (`thuyanh316/dorado-thicket/1`). Chín ô DT còn chạy gồm s41 của
DAGSNet/CNN-BiGRU/FeatureBERT và sáu seed của mixed case1/case3. CSV 10 metric, exact ref và tình trạng
backup xem [bàn giao](../operations/continue.md) và [backup](../operations/backup.md#github-release--mobihet-dt-5k).
