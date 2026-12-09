# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: Nguyễn Mạnh Tường
- MSSV: 2A202603646
- Nhánh chính: ROBOT (nhánh phụ AV ở cuối)
- Dùng AI thế nào (nếu có): Có dùng AI (Claude Code, Codex) hỗ trợ viết code, chạy phân tích và soạn báo cáo; tôi rà soát lại và chịu trách nhiệm về code và số liệu trong bài.
- Nền tảng: python 3.10.12 · numpy 2.2.6 · Linux x86_64.

Quy ước bảng: metric là **trung bình 4 seed**, split/density theo cột hoặc chú thích; A là normal. Diagnose/audit đếm **tổng** bốn seed tuning. Blockquote giữ nguyên dự đoán.

## Đối chiếu rubric (chỉ mục bằng chứng)

| Mục rubric | Ở đâu trong bài |
|---|---|
| 1. TODO qua test (30) | Mục 1: `27 passed`; `src/robot/robot_lab/solution.py` |
| 2. Thí nghiệm A, B, C (15) | Mục 2, 3, 4: dự đoán chép nguyên văn từ `results.json`, bảng số, đối chiếu đúng/sai từng ý; thứ tự predict → chạy trong `src/robot/results/runs.csv` |
| 3. Thí nghiệm D (15) | Mục 6: giả thuyết ghi trước lần chạy D đầu tiên; một khoá `reid_memory`; 4 lần thử chỉ trên tuning (`results/D_tuning.csv`); `D --final` một lần, eval normal và dense (`results/D.csv`); bằng chứng `diagnose` trước/sau |
| 4. Báo cáo · Bộ lọc (8) | Mục 2: Q, R chọn thế nào; NIS 3.129 so với 4; ảnh hưởng của gate và ghép cặp; ba nhóm ô cùng tỉ lệ q/r |
| 4. Báo cáo · Liên kết (8) | Mục 3: bậc tăng nhiều nhất trên eval và cơ chế; Hungarian so với greedy; kết luận ở dense |
| 4. Báo cáo · Lỗi còn lại (8) | Mục 5: bảng `diagnose`, nhóm khoảng mất dấu và cờ ngữ cảnh, ví dụ seed 208899 / 37.7 s / #26 → #37 kèm ảnh trình xem, thông tin còn thiếu |
| 4. Báo cáo · Metric (6) | Mục 7: MOTA tăng trong khi HOTA, IDF1 giảm, và vì sao |
| 5. Tái lập (10) | `python verify.py --mssv 2A202603646 --rerun`: 0 FAIL ở cả `src/robot/` và `src/av/` |
| Bonus Robot (+10) | Mục 8: `reid_lookup` qua test, bật `reid_memory` trong D, IDSW / IDF1 / HOTA, soi cặp người mặc giống nhau |
| Nhánh phụ AV (+10) | `# Nhánh phụ` cuối bài: mục 2–5 và D của AV; đoạn "So sánh hai nhánh" có số của cả hai nhánh |

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối):

```text
27 passed in 0.46s
```

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): TODO 4 khó nhất. Chỗ dễ sai đầu tiên, và cũng là chỗ test `test_todo4_gate_before_hungarian_keeps_most_pairs` bắt, là giải Hungarian trên ma trận gốc rồi mới lọc cặp vượt gate, làm mất cặp hợp lệ. Ví dụ `[[.49,.51],[0,.49]]`, `max_cost=.5`: giải ma trận gốc chọn `(0,1),(1,0)` tổng `.51`, lọc mất `(0,1)`; gate trước sẽ chọn `(0,0),(1,1)`. TODO 6 còn phải đổi chỉ số ma trận con về chỉ số gốc.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`):

> Tôi đoán HOTA (trung bình 4 seed tuning, normal) cao nhất ở q lớn (1.2 hoặc 2.4) với r nhỏ (0.03 hoặc 0.015), không phải ở mặc định q 0.6 · r 0.06. Cơ chế: A chưa bật bù chuyển động camera, nên khi robot quay khoảng 0.5 rad/s cả ảnh trượt khoảng 30 px mỗi khung, gia tốc biểu kiến của box lớn hơn nhiều so với sigma_a = 0.6·h; q nhỏ làm box dự đoán trễ, IoU tụt dưới gate 0.2 và track bị đứt. Nhiễu thật của detector chỉ khoảng 0.015–0.03·h, nên r 0.06 làm bộ lọc tin phép đo quá ít. NIS_mean của cấu hình chọn tôi đoán lệch khỏi 4 (số chiều phép đo) vì chuyển động khi quay không Gauss. Hai ô có cùng tỉ lệ q/r cho HOTA gần như bằng nhau, vì gain Kalman chỉ phụ thuộc tỉ lệ Q/R và gate dùng IoU chứ không dùng S, nhưng NIS khác nhau khoảng 4 lần khi q và r cùng gấp đôi (S tăng 4 lần).

|  | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---:|---:|---:|---:|
| mặc định | q 0.6 · r 0.06 | 0.290 | 0.277 | 2.355 |
| chọn | q 2.4 · r 0.03 | 0.322 | 0.315 | 3.129 |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? Tôi kết luận **gần vừa, hơi thận trọng**: NIS_mean 3.129 (eval, normal, trung bình 4 seed), thấp hơn 4 một khoảng 0.871 (3.129 − 4 = −0.871). Gate IoU ≥ 0.2 và bước ghép cắt đuôi sai lệch lớn, kéo NIS xuống; ghép nhầm lúc người cắt nhau kéo lên. Trong `world.py`, σ tâm ≈ `(0.015h+1)·extra`, σ rộng ≈ `40%·0.03h·extra`, σ cao `0.03h·extra`; R dùng `0.03h` cả bốn chiều, khai báo quá lớn cho chiều rộng khi ít che.
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. Ba nhóm tuning, normal, trung bình 4 seed:

| các ô cùng q/r (theo thứ tự) | HOTA tuning normal | NIS_mean tuning normal |
|---|---:|---:|
| q 0.3 · r 0.015; q 0.6 · r 0.03; q 1.2 · r 0.06 | 0.306 → 0.306 → 0.305 | 25.721 → 6.709 → 1.761 |
| q 0.6 · r 0.015; q 1.2 · r 0.03; q 2.4 · r 0.06 | 0.319 → 0.319 → 0.319 | 16.974 → 4.444 → 1.199 |
| q 1.2 · r 0.015; q 2.4 · r 0.03 | 0.322 → 0.322 | 12.100 → 3.192 |

Q, R cùng ∝ h²; nhân q, r với c làm P, S xấp xỉ nhân c². Gain `K = PHᵀS⁻¹` và box giữ nguyên; gate IoU độc lập S nên HOTA gần bất biến. `NIS = yᵀS⁻¹y` chia c²: gấp đôi thì giảm khoảng bốn lần. Chênh HOTA một phần nghìn do P vận tốc ban đầu dùng `1.0·h`, không co theo c. HOTA chọn tỉ lệ; NIS kiểm thang tuyệt đối.

- Dự đoán đúng hay sai, ở điểm nào, và vì sao? Tôi đúng hướng q lớn/r nhỏ, bất biến tỉ lệ và hệ số bốn. “NIS lệch khỏi 4” là lệch **thấp**; phải xét cả gate và R.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`):

> Tôi đoán trên seed eval, normal, bậc tăng HOTA nhiều nhất là '+ bù chuyển động camera' (so với bậc ByteTrack 2 tầng), và '+ ReID + CMC' cho HOTA và IDF1 cao nhất, IDSW thấp nhất. Cơ chế: ở A còn khoảng 130 IDSW mỗi seed vì khi robot quay cả ảnh trượt khoảng 30 px mỗi khung; CMC dời tâm box dự đoán theo homography từ yaw odometry nên box dự đoán nằm lại trên người và IoU qua gate 0.2. Hungarian so với greedy chênh rất nhỏ (dưới 0.005 HOTA) vì sau gate IoU mỗi track thường chỉ còn 1 ứng viên nên hai cách gán gần như trùng nhau. ByteTrack tăng vừa phải nhờ giữ track của người bị cột hoặc người khác che (detection điểm 0.2–0.5). Ngoại hình một mình tăng ít vì luật BoT-SORT chỉ dùng ngoại hình khi IoU ≥ 0.5 và detection điểm cao, chủ yếu sửa lúc hai người cắt nhau. Ở dense thứ tự giữ nguyên nhưng ByteTrack và ngoại hình đóng góp nhiều hơn vì che khuất và cắt nhau nhiều hơn.

IDF1, IDSW dưới đây là eval, normal; toàn bảng trung bình 4 seed.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| IoU · greedy · 1 tầng | 0.300 | 0.364 | 125.5 | 0.262 |
| IoU · Hungarian · 1 tầng | 0.301 | 0.367 | 123.75 | 0.262 |
| + ByteTrack 2 tầng | 0.315 | 0.376 | 121.5 | 0.275 |
| + ngoại hình (ReID) | 0.318 | 0.378 | 115.25 | 0.276 |
| + bù chuyển động camera | 0.365 | 0.405 | 89 | 0.324 |
| + ReID + CMC | 0.374 | 0.419 | 82.25 | 0.326 |

- Bậc tăng HOTA nhiều nhất và cơ chế: + CMC so với ByteTrack, HOTA 0.315 → 0.365 (eval, normal, trung bình 4 seed), IDSW 121.5 → 89 (eval, normal, trung bình 4 seed), DetA 0.471 → 0.557 (eval, normal, trung bình 4 seed). Quay 0.5 rad/s gây trượt khoảng 30 px/khung; homography từ yaw odometry dời tâm đúng chỗ, tránh mất track.
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): HOTA 0.300 → 0.301 (eval, normal, trung bình 4 seed), chênh một phần nghìn; dense cùng HOTA 0.262 (eval, dense, trung bình 4 seed). Gate IoU 0.2 thường để lại một ứng viên/track; ít xung đột nên greedy đạt tối ưu.
- `dense` có đổi kết luận không: CMC vẫn lớn nhất, HOTA 0.275 → 0.324 (eval, dense, trung bình 4 seed); ReID + CMC tốt nhất như dự đoán. ByteTrack tăng vừa, dense không tăng nhiều hơn normal. Ngoại hình riêng chỉ đưa HOTA 0.275 → 0.276 (eval, dense, trung bình 4 seed), nhỏ hơn HOTA 0.315 → 0.318 (eval, normal, trung bình 4 seed): trái dự đoán. Che nhiều làm tăng detection điểm thấp, ngoại hình chỉ dùng điểm ≥ high; embedding nhiễu theo `0.25+0.6(1-vis)` và luật BoT-SORT chỉ tin ngoại hình khi IoU ≥ 0.5.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`):

> Tôi đoán HOTA (trung bình 4 seed tuning, normal) cao nhất ở max_age 60 với n_init 1 hoặc 3; max_age 5 tệ nhất. Cơ chế: người bị cột hoặc người khác che 1–3 s, hay ra khỏi khung khi robot quay, cần track được giữ đủ lâu để ghép lại đúng ID; max_age 5 (0.5 s) xoá track quá sớm nên IDSW tăng mạnh. Track đang dự đoán không được xuất (output_coast 0) nên max_age dài gần như không thêm FP. n_init 1 xác nhận track ngay nên thấy người sớm hơn (DetA tăng) nhưng FP tăng nhẹ vì ma-nơ-canh và detection sai điểm cao cũng thành track; n_init 5 làm mất các khung đầu và người hay bị che (detection điểm thấp không nuôi track tentative) khó được xác nhận, nên HOTA và DetA giảm, IDSW có thể tăng vì track mới đứt quãng.

- Cấu hình chọn, FP và IDSW so với mặc định (eval): tôi chọn `n_init 1 · max_age 30`. Bảng eval, normal, trung bình 4 seed:

| cấu hình | HOTA | DetA | FP | IDSW | IDF1 | MOTA |
|---|---:|---:|---:|---:|---:|---:|
| n_init 3 · max_age 30 | 0.374 | 0.558 | 12 | 82.25 | 0.419 | 0.625 |
| n_init 1 · max_age 30 | 0.391 | 0.595 | 23.75 | 96 | 0.429 | 0.664 |

- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): n_init nhỏ thấy người sớm, DetA tăng nhưng FP gần gấp đôi, IDSW tăng: mảnh track một–hai khung thành ID mới. Tôi đoán FP tăng nhẹ, thực tế đáng kể hơn. Với cùng n_init, max_age 5 luôn cho HOTA thấp nhất và nhiều IDSW hơn; riêng n_init 1 có IDSW 107.75 (tuning, normal, trung bình 4 seed).

Tôi sai khi đoán max_age 60 tốt nhất: cùng n_init 1, max_age 30 có HOTA 0.4089 còn max_age 60 có HOTA 0.4086 (tuning, normal, trung bình 4 seed), gần như hoà; runner chọn 30 vì cao hơn ở chữ số thứ tư. Sau khoảng 3 s, box vận tốc không đổi (CV) trôi khỏi người, IoU không ghép lại được; giữ thêm vô ích, gợi ý re-ID ngoại hình ở D.

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike): density normal; các cờ turning/lookalike có thể chồng lên nhóm gap.

| cấu hình | id_changes | swap_0gap | gap_2_29 | reentry_30plus | while_turning | lookalike |
|---|---:|---:|---:|---:|---:|---:|
| trước D (cấu hình C, commit 5d4cc2d) | 374 | 22 | 166 | 186 | 255 | 48 |
| cuối (D reid-600, results/diagnose_tuning.csv) | 262 | 22 | 166 | 74 | 148 | 35 |

- Loại đổi ID nhiều nhất và giải thích: Cuối D nhiều nhất là `gap_2_29`: cột/người che làm mất hoặc hạ điểm detection; coast CV làm box lệch, detection bị giành. Re-ID chỉ cứu track đã xoá, không cứu khoảng ngắn. Cờ ngữ cảnh hay đi kèm nhất là `while_turning`: 148/262 lần đổi ID (tổng 4 seed tuning); trong riêng nhóm `gap_2_29` là 75/166, còn `lookalike` 25/166 (đếm từ `results/diagnose_tuning_events.csv`, nhóm theo `gap_frames` như `diagnose`: ≤ 1, 2–29, ≥ 30). Khi robot quay, người dễ bị cột che hoặc ra mép ảnh, và CMC chỉ dời tâm box nên box dự đoán vẫn lệch.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem, kèm ảnh nếu có: seed 208899, 37.7 s, person 25, #26 → #37, gap 2 khung, lookalike=True, turning=False. Ảnh có nhóm box chồng giữa: trước #26, #37 cạnh nhau; sau #26 mất, #37 ở người 25.

Khung 375, trước sự kiện:

![](img/robot_event_before.png)

Khung 378, sau sự kiện:

![](img/robot_event_after.png)

Các dòng cùng seed trong `diagnose_tuning_events.csv`, từ 36.2 đến 38.3 s, đều turning=False:

| t (s) | person | ID cũ → mới | gap (khung) | lookalike |
|---|---:|---:|---:|---:|
| 36.2 | 28 | #29 → #26 | 1 | False |
| 36.6 | 18 | #26 → #29 | 6 | False |
| 36.7 | 26 | #30 → #37 | 28 | False |
| 37.2 | 1 | #5 → #38 | 7 | True |
| 37.5 | 25 | #33 → #26 | 10 | True |
| 37.7 | 25 | #26 → #37 | 2 | True |
| 37.8 | 26 | #37 → #33 | 2 | False |
| 38.3 | 26 | #33 → #26 | 5 | False |

ID 26, 29, 33, 37 xoay vòng giữa người 18, 25, 26, 28: đổi dây chuyền trong đám đông; dòng person 1 là sự kiện riêng. Cờ lookalike do người 25 thuộc cặp (24, 25), còn đối tượng tráo trong chuỗi là người 26, không phải hai người mặc giống.

- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): trong ảnh, bốn người này có box chồng lên nhau nên IoU không phân biệt được, nhưng họ đứng ở độ sâu khác nhau. Tracker cần **vị trí trên mặt sàn / độ sâu** của từng người (suy ra từ đáy box, camera cao 1 m và tiêu cự 600 px, rồi đưa về hệ world bằng odometry) để theo dõi chuyển động trong hệ world, cùng **thứ tự che khuất** (ai đứng trước) và đặc trưng ngoại hình đáng tin khi người bị che một phần (hiện ngoại hình chỉ dùng cho detection điểm cao).

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`):

> Giả thuyết: chỉ đổi một khoá reid_memory (bật re-ID dài hạn, giữ reid_dist mặc định 0.15) so với cấu hình chọn ở C sẽ giảm IDSW và tăng IDF1, AssA, HOTA (trung bình 4 seed, cả normal và dense), DetA gần như không đổi. Bằng chứng trước: diagnose trên cấu hình C (4 seed tuning) có reentry_30plus 186/374 lần đổi ID, nhóm lớn nhất, và 255 lần khi robot quay: người ra khỏi khung khi robot quay rồi quay lại sau hơn 3 s, track đã bị xoá (max_age 30) nên nhận ID mới. Cơ chế: lưu đặc trưng EMA của track confirmed đã xoá, khi detection điểm cao mở track mới thì tìm phần tử gần nhất với 1 − cos ≤ 0.15 và trả lại ID cũ; chỉ đổi ID chứ không đổi box nên DetA giữ nguyên. Rủi ro: cặp người mặc giống nhau có 1 − cos nguyên mẫu khoảng 0.09 < 0.15 nên có thể lấy nhầm ID của nhau (lookalike tăng), và nhớ quá lâu thì gallery đông hơn, dễ nhầm hơn; tôi đoán mức nhớ vừa (khoảng 100–200 khung) tốt nhất. Thử vài giá trị reid_memory trên tuning, chọn theo HOTA trung bình 4 seed tuning normal, rồi D --final một lần.

- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`: mọi cột trung bình 4 seed.

| nhãn | thay đổi duy nhất | HOTA tuning normal | HOTA tuning dense | IDSW tuning normal |
|---|---:|---:|---:|---:|
| reid-50 | reid_memory=50 | 0.438 | 0.384 | 74.5 |
| reid-100 | reid_memory=100 | 0.473 | 0.401 | 65.5 |
| reid-200 | reid_memory=200 | 0.500 | 0.420 | 61.25 |
| reid-600 | reid_memory=600 | 0.517 | 0.436 | 59 |

Tôi chọn reid-600 theo luật HOTA tuning normal cao nhất đã ghi trước. 600 khung phủ lượt 60 s; lớn hơn không thêm lịch sử.

- Thay đổi (nội dung tệp JSON), `configs/reid-600.json` tính từ `src/robot/`:

```json
{"reid_memory": 600}
```

Bảng từ `D.final.means`, trung bình 4 seed:

|  | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.409 | 0.359 | 0.391 | 0.346 | 96 |
| reid-600 | 0.517 | 0.436 | 0.469 | 0.416 | 65 |

- Kết luận và cơ chế (kể cả khi không cải thiện): re-ID khôi phục ID từ EMA ngoại hình, giữ box. DetA 0.595 → 0.594 (eval, normal, trung bình 4 seed), FP 23.75 → 23.75 (eval, normal, trung bình 4 seed): gần nguyên trạng, chỉ cải thiện liên kết. Tổng diagnose tuning normal: reentry_30plus 186 → 74, while_turning 255 → 148, lookalike 48 → 35. Tôi đúng hướng cải thiện, sai mức nhớ 100–200 tốt nhất: audit normal có 199/222 lần lấy lại đúng người; nhớ lâu cứu người trở lại sau cú quay dài, ít thêm lỗi.

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: bảng C tuning, normal, trung bình 4 seed:

| cấu hình | MOTA | HOTA | IDF1 | AssA | IDSW |
|---|---:|---:|---:|---:|---:|
| n_init 3 · max_age 30 | 0.636 | 0.394 | 0.434 | 0.274 | 78 |
| n_init 1 · max_age 5 | 0.668 | 0.375 | 0.386 | 0.234 | 107.75 |

n_init 1/max_age 5 tăng MOTA nhưng giảm HOTA, IDF1, AssA, tăng IDSW. `MOTA = 1 − (FN+FP+IDSW)/GT` chủ yếu phản ánh phát hiện; mỗi đổi ID chỉ trừ một lần. IDF1 ghép mỗi người với một ID cho cả chuỗi, nên mảnh track bị phạt theo số khung. HOTA là `√(DetA·AssA)` từng ngưỡng rồi trung bình, không phải căn hai số đã in. Ở D, MOTA 0.664 → 0.671 (eval, normal, trung bình 4 seed) chỉ nhích nhẹ, trong khi IDF1 0.429 → 0.570 (eval, normal, trung bình 4 seed) tăng rõ.

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

`test_bonus_reid_lookup` pass trong 27 test; D bật `reid_memory`. Bảng eval, trung bình 4 seed, C-chosen → reid-600:

| density | IDSW C → D | IDF1 C → D | HOTA C → D |
|---|---:|---:|---:|
| normal | 96 → 65 | 0.429 → 0.570 | 0.391 → 0.469 |
| dense | 150.5 → 109.5 | 0.386 → 0.509 | 0.346 → 0.416 |

Audit **chỉ bốn seed tuning**, script `report/individual/tools/reid_audit.py`. Theo docstring: người trước của ID là đa số ghép GT Hungarian một-một, IoU ≥ 0.5 trên output quá khứ; hoà chọn person nhỏ nhất. GT chỉ phục vụ audit. `1−cos` dùng mọi cặp detection điểm ≥ 0.6 xuyên thời gian, chéo twins hoặc trong cùng người; trung vị gộp khoảng cách, không trung bình trung vị seed. Embedding có nhiễu.

| density | n_reid | correct | wrong_twin | wrong_other | false_positive_det | unknown_prev | trung vị chéo twins | trung vị cùng người |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 222 | 199 | 8 | 6 | 1 | 8 | 0.135 | 0.056 |
| dense | 301 | 267 | 11 | 18 | 0 | 5 | 0.147 | 0.057 |

Trung vị chéo twins 0.135 (tuning, normal, gộp 4 seed) thấp hơn ngưỡng reid_dist 0.15, còn cùng người 0.056. Ngưỡng khoảng 0.10, nằm giữa hai trung vị, có thể bớt nhầm twins; tôi **không thử** vì ngoài một thay đổi của D. Trung vị không bảo đảm tách hai phân bố.

HOTA audit trùng `D_tuning.csv` từng seed, trung bình khớp `results.json` trong sai số làm tròn: HOTA 0.517 (tuning, normal, trung bình 4 seed) và HOTA 0.436 (tuning, dense, trung bình 4 seed). Audit chưa chứng minh tỉ lệ đúng ở eval.

# Nhánh phụ

AV — tôi chạy cùng cách pytest, dòng cuối:

```text
24 passed in 0.61s
```

## 2. Bộ lọc · thí nghiệm A (AV)

**Dự đoán ban đầu**:

> Tôi đoán HOTA (trung bình 4 seed tuning, normal) cao nhất ở sigma_a 2–4 với σR×1 hoặc ×2, không phải mặc định sigma_a 1 · σR×1. Cơ chế: nhiễu LiDAR thật lớn hơn R danh định (nhân 1 + 0.6·phần bị che, cộng 0.05 m cho xe máy, mưa) và xe máy lượn đổi làn có gia tốc ngang lớn hơn 1 m/s², nên ở mặc định bộ lọc tự tin quá: NIS_mean ≫ 2, cổng χ² 9.21 loại nhầm phép đo đúng của track, track mất và sinh ID mới. Tăng sigma_a hoặc r_scale làm S lớn hơn, NIS giảm về gần 2 và ghép lại được. Nhưng HOTA và NIS không chọn cùng một ô: ô có NIS gần 2 nhất nằm ở σa / σR lớn hơn ô có HOTA cao nhất, vì cổng quá rộng nhận cả bóng ma mưa, biển báo và xe bên cạnh (hai xe máy song song), còn σR lớn làm vị trí ước lượng trễ và RMSE tăng.

Bảng normal, trung bình 4 seed:

|  | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---:|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.461 | 0.441 | 2.588 |
| chọn | σa 8 · σR×2 | 0.622 | 0.599 | 0.845 |

- NIS so với 2: NIS_mean 0.845 (eval, normal, trung bình 4 seed) < 2, bộ lọc **thận trọng quá** (underconfident). Ô có NIS gần 2 nhất trên lưới là `σa 8 · σR×1`, NIS_mean 2.330 (tuning, normal, trung bình 4 seed), không phải ô thắng HOTA. Vậy dự đoán “HOTA và NIS không chọn cùng một ô” đúng, nhưng lý do tôi nêu sai chiều: tôi nghĩ cổng rộng sẽ có hại vì nhận bóng ma và xe bên cạnh, thực tế trong cảnh này cổng rộng (S lớn) có lợi hơn hại vì nó giữ được track của xe máy lượn và xe ra khỏi bóng xe buýt. HOTA chọn σR×2 dù NIS nói R đã quá lớn: NIS đo độ trung thực của bộ lọc, HOTA đo kết quả tracking, và cổng χ² nối hai thứ đó. Tôi cũng đoán sai mức σa tối ưu (2–4, thực tế 8).
- Cùng tỉ lệ σa/σR, HOTA và NIS có thay đổi không? Bảng tuning, normal, trung bình 4 seed:

| các ô cùng σa/σR | HOTA tuning normal | NIS_mean tuning normal |
|---|---:|---:|
| σa 1 · σR×1; σa 2 · σR×2 | 0.461 → 0.577 | 2.692 → 1.116 |
| σa 2 · σR×1; σa 4 · σR×2 | 0.495 → 0.606 | 2.636 → 0.940 |
| σa 4 · σR×1; σa 8 · σR×2 | 0.531 → 0.622 | 2.514 → 0.837 |

Khác Robot, HOTA **đổi**: gate χ² 9.21 dùng S tuyệt đối; nhân hai độ lệch chuẩn với hai làm S xấp xỉ nhân bốn, cổng rộng gấp đôi khoảng cách. Tập ghép đổi, NIS giảm không đúng hệ số bốn.

## 3. Liên kết · thí nghiệm B (AV)

**Dự đoán ban đầu**:

> Tôi đoán trên seed eval, normal, bậc tăng HOTA nhiều nhất là đổi Euclid 2 m sang Mahalanobis (cùng greedy, 1 tầng). Cơ chế: cổng Euclid cố định 2 m không theo độ bất định; vật ở xa (σ tăng theo khoảng cách) và xe vừa ra khỏi bóng xe buýt có vị trí dự đoán lệch hơn 2 m nên bị loại và sinh ID mới, còn cổng Mahalanobis nới theo P, nhất là khi σa 8 · σR×2 làm P lớn. Hungarian so với greedy chênh rất nhỏ (dưới 0.005 HOTA) vì xe trên đường cách nhau xa hơn độ bất định, sau gate mỗi track hầu như chỉ có một ứng viên. ByteTrack tăng ít, nhờ vài điểm LiDAR điểm thấp của xe bị xe buýt che một phần. Bậc cuối Euclid · Hungarian · 2 tầng thấp hơn Mahalanobis 2 tầng nhưng khoảng cách thu hẹp vì R đã chỉnh ở A. Ở dense (16 xe máy) thứ tự giữ nguyên, Mahalanobis còn quan trọng hơn vì xe máy sát nhau làm cổng Euclid ghép nhầm.

IDF1, IDSW là eval, normal; mọi cột trung bình 4 seed.

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.575 | 0.656 | 9.5 | 0.543 |
| Mahalanobis · greedy · 1 tầng | 0.567 | 0.646 | 37.75 | 0.519 |
| Mahalanobis · Hungarian · 1 tầng | 0.573 | 0.643 | 26 | 0.538 |
| + ByteTrack 2 tầng | 0.599 | 0.695 | 27.5 | 0.563 |
| Euclid 2 m · Hungarian · 2 tầng | 0.599 | 0.696 | 8.5 | 0.569 |

- Bậc tăng HOTA nhiều nhất và cơ chế: ByteTrack, HOTA 0.573 → 0.599 (eval, normal, trung bình 4 seed), giữ phép đo điểm thấp khi xe bị che. Mahalanobis không hơn Euclid cùng greedy một tầng: HOTA 0.575 → 0.567 (eval, normal, trung bình 4 seed). Tôi đoán sai: σa 8 · σR×2 đã mở cổng rộng, xe cách xa nhau; nới thêm không giúp phân biệt.
- Hungarian so với greedy: HOTA 0.567 → 0.573 (eval, normal, trung bình 4 seed), IDSW 37.75 → 26; dense HOTA 0.519 → 0.538 (eval, dense, trung bình 4 seed), lớn hơn mức “dưới 0.005” tôi đoán. Khác Robot (chênh 0.001), ở AV cổng Mahalanobis với σa 8 · σR×2 rất rộng nên mỗi track còn **nhiều ứng viên** sau gate, nhất là hai xe máy sát nhau; khi có xung đột, greedy lấy cặp rẻ nhất trước và đẩy track kia sang phép đo sai, còn Hungarian tối ưu tổng. Cổng IoU 0.2 của Robot chặt hơn nên hiếm xung đột.
- `dense` có đổi kết luận không: Euclid hai tầng đạt HOTA 0.569 (eval, dense, trung bình 4 seed), hơn HOTA 0.563 (eval, dense, trung bình 4 seed). Tôi sai về Mahalanobis luôn hơn/thứ tự giữ nguyên; normal hai tầng gần ngang.

## 4. Vòng đời · thí nghiệm C (AV)

**Dự đoán ban đầu**:

> Tôi đoán HOTA (trung bình 4 seed tuning, normal) cao nhất ở n_init 3 · max_age 40; max_age 3 tệ nhất. Cơ chế: xe buýt dừng 7 s che xe phía sau và xe máy bị xe khác che vài giây, max_age 3 (0.3 s) xoá track gần như ngay khi bị che nên lúc xe hiện lại nhận ID mới, IDSW tăng; max_age 40 (4 s) giữ được phần lớn quãng che. Rủi ro của max_age dài: với σa 8, P của track đang dự đoán phình nhanh nên cổng Mahalanobis rất rộng, track cũ có thể giành phép đo của xe khác. n_init 1 làm FP tăng vì biển báo bên đường và bóng ma mưa có điểm vượt new_thresh vài khung cũng thành track confirmed; n_init 5 bớt FP nhưng mất các khung đầu của mỗi xe nên DetA và HOTA giảm nhẹ.

- Cấu hình chọn, FP và IDSW so với mặc định (eval): `n_init 1 · max_age 10`; bảng eval, normal, trung bình 4 seed:

| cấu hình | HOTA | FP | IDSW |
|---|---:|---:|---:|
| n_init 3 · max_age 10 | 0.599 | 2 | 27.5 |
| n_init 1 · max_age 10 | 0.619 | 24.25 | 35.5 |

- Đánh đổi: n_init 1 thấy sớm, tăng FP như đoán; tôi sai max_age 40: cùng n_init 1, IDSW 15.25 → 80 (tuning, normal, trung bình 4 seed); với n_init 3 cũng IDSW 9 → 63.75 (tuning, normal, trung bình 4 seed). P phình khi coast, gate rộng, track cũ giành phép đo xe khác: đúng rủi ro đã đoán.

## 5. Lỗi còn lại · diagnose và trình xem (AV)

Tổng 4 seed tuning, normal, cấu hình C:

| cấu hình | swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---|---:|---:|---:|---:|---:|---:|---:|
| C-chosen | 28 | 28 | 6 | 56 | 6 | 16 | 3 |

- Loại đổi ID nhiều nhất và giải thích: swap_0gap và gap_2_10, chủ yếu xe máy; liên kết nhầm khi xe sát nhau hoặc vừa trở lại sau che ngắn.
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới), từ `results/diagnose_tuning_events.csv`: seed 585135, hai xe máy song song (actor 17 và 18, `pair_bike=True`) tráo ID qua lại: 5.5 s actor 17 #6 → #9 và actor 18 #9 → #6, 5.6 s actor 17 #9 → #6, 5.7 s actor 17 #6 → #9. Bốn lần đổi ID trong 0.3 s, mỗi lần gap 1–3 bước: hai xe cách nhau hơn 1 m một chút (README), tức cỡ độ bất định của cổng, nên chi phí Mahalanobis của hai cách ghép gần bằng nhau và nhiễu đo quyết định cách ghép từng khung.
- Tracker cần thêm thông tin gì: phép đo hiện chỉ có tâm `[x, y]`; cần box 3D / hướng (heading) và kích thước từ cụm điểm LiDAR, hoặc đặc trưng hình dạng của cụm điểm, để tách hai xe máy sát nhau; ngoài ra mô hình chuyển động theo làn (vận tốc ngang nhỏ) sẽ phạt cách ghép làm hai xe “nhảy” ngang.

## D ngắn (AV) · ORU

**Giả thuyết**:

> Giả thuyết: chỉ bật oru=True (OC-SORT re-update) so với cấu hình chọn ở C hầu như không đổi HOTA và IDSW (chênh dưới 0.005 HOTA, trung bình 4 seed, normal và dense), RMSE_pos có thể giảm rất nhẹ. Cơ chế: ORU chỉ chạy khi track được ghép lại sau quãng thiếu phép đo, mà với max_age 10 quãng đó tối đa 11 bước (1.1 s); trên đường thẳng xe đi gần như vận tốc không đổi nên vận tốc cũ khi predict suông đã gần đúng, đoạn thẳng ảo từ z_last tới z_new chỉ sửa chút ít vận tốc. Diagnose trên C cho thấy đa số đổi ID là swap_0gap và gap_2_10 của xe máy, không phải quãng che dài, nên ORU (chỉ sửa trạng thái sau khi đã ghép lại) không chặn được lần ghép nhầm. Xe máy lượn thì đoạn thẳng ảo sai hình dạng nên có thể hại nhẹ.

Thử duy nhất `{"oru": true}`; bảng `D.final.means`, trung bình 4 seed:

|  | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.633 | 0.599 | 0.619 | 0.585 | 35.5 |
| oru | 0.631 | 0.599 | 0.609 | 0.581 | 38.75 |

ORU giảm nhẹ HOTA cả bốn ô. Nó nội suy phép đo ảo từ trạng thái cuối, update lại **sau** khi ghép nên không chặn ghép nhầm. CV hợp đường thẳng; nội suy thẳng có thể hại xe máy lượn. Tôi đúng hướng ít ích, sai giới hạn eval normal và kỳ vọng RMSE_pos giảm: RMSE_pos 0.288 → 0.289 (eval, normal, trung bình 4 seed) m.

## So sánh hai nhánh

Hai thang B tăng ở hai bước khác nhau vì thứ làm hỏng liên kết ở hai cảnh khác nhau. **Robot**: tracker làm việc trong toạ độ ảnh, nên mỗi lần robot quay (khoảng 0.5 rad/s, gần 30 px mỗi khung) cả cảnh trượt ngang và box dự đoán theo vận tốc không đổi rơi khỏi người, IoU tụt dưới gate. Bậc bù chuyển động camera sửa đúng lỗi này: HOTA 0.315 → 0.365 (eval, normal, trung bình 4 seed), bậc lớn nhất, còn ByteTrack chỉ 0.301 → 0.315. **AV**: tracker làm việc trong hệ world với tư thế ego biết trước (Day 21), nên chuyển động của chính xe đã được trừ khi đổi hệ; không có bước nào giống CMC để làm. Thứ phá liên kết là che khuất (xe buýt dừng, xe khác) khiến vật chỉ còn vài điểm LiDAR điểm thấp. Bậc ByteTrack dùng chính các phép đo điểm thấp đó: HOTA 0.573 → 0.599 (eval, normal, trung bình 4 seed), bậc lớn nhất của AV. Hungarian so với greedy cũng khác: gần như bằng nhau ở Robot (0.300 → 0.301) vì cổng IoU chặt, rõ hơn ở AV (0.567 → 0.573, dense 0.519 → 0.538) vì cổng Mahalanobis rộng để lại nhiều ứng viên.
