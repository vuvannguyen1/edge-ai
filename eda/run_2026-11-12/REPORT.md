# Báo cáo EDA và phân tích lỗi sau train – run `det_194k` (12/11/2026)

Chạy lại toàn bộ: `python eda/run_2026-11-12/run_eda.py --data . --det runs/det_194k/det_int8.tflite`
(khoảng 7 phút trên CPU). Số liệu đầy đủ ở `metrics.json`, hình ở `figs/`, dự đoán đã lưu ở `cache/preds_{int8,float}.json`.

## Kết luận ngắn

- **mouse và toy_car thấp vì chúng nhỏ, không phải vì bản thân lớp khó.** 77% vật của hai lớp này có cạnh ngắn dưới 16 px ở input 160×160. Trong cùng một nhóm kích thước, recall của chúng ngang các lớp khác.
- **Vật nhỏ chỉ thật sự hỏng khi nằm sát hoặc bị vật khác che.** Vật 8–16 px đứng riêng có recall 0,93; chạm vật khác còn 0,80; chồng lấn còn 0,66.
- **Mô hình mất điểm nhiều nhất ở lỗi định vị (+3,3 điểm mAP nếu sửa hết) và nhầm lớp (+2,8).** Box trùng và FP nền cộng lại chỉ khoảng +0,6.
- **Thí nghiệm nên làm trước: input 192×192.** Tinh chỉnh hậu xử lý chỉ thêm được tối đa khoảng +0,2 điểm mAP.
- **Chung kết là điểm yếu lớn hơn Kaggle:** với bộ ngưỡng `FINAL`, COUNT đúng 80%, LIST khớp chuỗi chỉ 40%.

## Lưu ý về phạm vi và những điểm khác với đề bài

- Không có `runs/det/`. Phân tích dùng `runs/det_194k/` (run duy nhất có mAP thật; `det_smoke` chỉ là chạy thử).
- Run khớp code hiện tại: input 160×160, 194.008 tham số, cấu trúc 111 lớp trùng với `build_model()`. Tuy nhiên `det/data.py`, `det/loss.py`, `det/model.py`, `det/train_det.py` (08:12) và `det/post.py` (08:48) được sửa **sau** khi run kết thúc (04:43), và `summary.json` của run chưa có khóa `imgsz` mà code hiện tại ghi ra. Phần hậu xử lý được kiểm chứng gián tiếp vì mAP tái tạo trùng khít; phần augmentation, gán target và loss thì không kiểm chứng được là giống lúc train. Mục A5 (xung đột gán target) dùng `encode_targets` hiện tại.
- Phép chia val nằm trong `det/train_det.py` (không phải `det/data.py`) và không tách thành hàm, nên script dựng lại đúng hai dòng đó (seed 42, `val_frac` 0,1 đọc từ argparse) rồi đối chiếu với `split.json`: trùng 600/600.
- `eda/` đã có file cũ nên toàn bộ code và kết quả mới nằm trong `eda/run_2026-11-12/`. Không ghi gì vào `runs/`, `pipeline/`, `train/`.
- Không đọc `test/` và `intent_test.csv` ở bất kỳ bước nào.
- Phần D có huấn luyện lại 5 fold TextCNN (khoảng 80 giây) để lấy margin trên CV; detection không train lại.

## 1. Bảng số liệu chính

### 1.1 Tái tạo mAP (Bước 0)

| | summary.json | tái tạo | lệch |
|---|---|---|---|
| mAP50 INT8 | 0,9088 | 0,9088 | 0,0000 |
| mAP50 float | 0,9094 | 0,9094 | 0,0000 |

Nếu Intent đạt 100% trên Kaggle thì public LB 92,916 tương ứng mAP50 khoảng 0,899, thấp hơn val khoảng 1 điểm. Val không bị rò rỉ (mục 1.6), nên val là thước đo tin được.

### 1.2 AP50 mỗi lớp và điểm vận hành (val, 600 ảnh, 3.894 vật)

| lớp | số GT | AP float | AP INT8 | AP@IoU0,3 | AP@IoU0,75 | recall @0,25 | precision @0,25 | % cạnh ngắn <16 px |
|---|---|---|---|---|---|---|---|---|
| bottle | 584 | 0,932 | 0,931 | 0,952 | 0,608 | 0,911 | 0,804 | 59,0 |
| cup | 572 | 0,933 | 0,931 | 0,951 | 0,754 | 0,895 | 0,878 | 41,4 |
| phone | 565 | 0,905 | 0,909 | 0,931 | 0,724 | 0,869 | 0,806 | 48,6 |
| book | 514 | 0,931 | 0,927 | 0,950 | 0,831 | 0,889 | 0,871 | 5,4 |
| **mouse** | 550 | 0,867 | 0,867 | 0,901 | 0,626 | 0,840 | 0,774 | **76,6** |
| box | 510 | 0,973 | 0,972 | 0,978 | 0,867 | 0,957 | 0,881 | 10,2 |
| **toy_car** | 599 | 0,826 | 0,825 | 0,866 | 0,523 | 0,805 | 0,735 | **77,5** |
| **tất cả** | 3.894 | 0,909 | 0,909 | 0,933 | 0,705 | 0,880 | | 46,5 |

Lượng tử hóa không gây mất điểm: ở score ≥ 0,25, float và INT8 cùng có 3.425 TP, FP là 777 so với 766. Hình: `figs/B1_pr_curves.png`.

### 1.3 Phân rã lỗi kiểu TIDE (INT8)

Số trong bảng là điểm AP50 tăng thêm nếu sửa hết loại lỗi đó, tính lại bằng `det.metrics.map50`. Các cột không cộng dồn được với nhau.

| loại lỗi | tất cả | mouse | toy_car | phone | bottle | cup | book | box |
|---|---|---|---|---|---|---|---|---|
| Sai vị trí (Loc, 0,1 ≤ IoU < 0,5) | **+3,32** | +5,32 | +5,69 | +2,67 | +3,23 | +2,52 | +2,70 | +1,12 |
| Sai lớp (Cls) | **+2,82** | +3,38 | +4,74 | +4,12 | +2,28 | +1,81 | +2,59 | +0,85 |
| Bỏ sót (Miss) | +0,63 | +1,41 | +1,68 | +0,10 | 0,00 | +0,34 | +0,87 | 0,00 |
| Sai cả lớp lẫn vị trí (Both) | +0,41 | +0,53 | +0,84 | +0,64 | +0,19 | +0,38 | +0,21 | +0,06 |
| Box trùng (Dupe) | +0,37 | +0,19 | +0,50 | +0,39 | +0,81 | +0,25 | +0,26 | +0,16 |
| FP nền (Bkg) | +0,22 | +0,61 | +0,20 | +0,11 | +0,05 | +0,31 | +0,19 | +0,07 |
| *Mọi FP* | +6,91 | +9,52 | +13,13 | +7,64 | +5,79 | +4,93 | +5,44 | +1,92 |
| *Mọi FN* | +3,81 | +6,92 | +7,43 | +2,45 | +1,98 | +3,48 | +3,14 | +1,29 |

Thứ tự ưu tiên khi phân loại FP: Dupe, Cls, Loc, Both, Bkg (khác TIDE gốc ở chỗ xét Cls trước Loc). Hình: `figs/B2_tide.png`.

### 1.4 Recall theo kích thước và mức chồng lấn (score ≥ 0,25)

| cạnh ngắn ở 160 px | số GT | trần recall (score ≥ 0,001) | recall | IoU trung bình của TP | mAP50 trong nhóm |
|---|---|---|---|---|---|
| < 8 px | 215 | 0,637 | **0,437** | 0,70 | 0,666 |
| 8–16 px | 1.599 | 0,953 | 0,839 | 0,79 | 0,822 |
| 16–32 px | 1.600 | 0,990 | 0,949 | 0,85 | 0,965 |
| ≥ 32 px | 480 | 0,994 | 0,981 | 0,89 | 0,989 |

| cạnh ngắn | đứng riêng (IoU với GT khác = 0) | chạm nhẹ (0 < IoU ≤ 0,1) | chồng lấn (IoU > 0,1) |
|---|---|---|---|
| < 8 px | 0,77 (n=88) | **0,22** (n=114) | 0,08 (n=13) |
| 8–16 px | 0,93 (n=744) | 0,80 (n=600) | **0,66** (n=255) |
| 16–32 px | 0,99 (n=753) | 0,96 (n=561) | 0,81 (n=286) |
| ≥ 32 px | 1,00 (n=152) | 0,99 (n=230) | 0,93 (n=98) |

Hình: `figs/B4_class_x_size.png`, `figs/B4_recall_groups.png`.

### 1.5 Mô phỏng chung kết trên val (INT8)

| chỉ số | `FINAL` (conf 0,35, IoU 0,5) | `KAGGLE` (conf 0,001) | tốt nhất khi quét |
|---|---|---|---|
| COUNT đúng, lớp có mặt | 0,799 | 0,009 | 0,813 (conf 0,35, IoU 0,3, `multi_label=False`) |
| COUNT đúng, mọi lớp | 0,841 | 0,020 | 0,852 |
| EXIST | 0,933 | 0,756 | 0,947 (conf 0,2) |
| LIST khớp chuỗi | **0,400** | 0,000 | 0,442 (conf 0,3 + NMS chéo lớp 0,5) |
| LOCATION (2.464 câu, lớp có đúng 1 vật) | 0,897 | 0,976 | 0,927 (conf 0,2) |

- COUNT sai chủ yếu do **đếm thiếu** (13,5% số câu) hơn là đếm thừa (6,6%). Theo số vật thật của lớp trong ảnh: 1 vật đúng 84,7%; 2 vật 63,7%; 3 vật 52,8%.
- COUNT thấp nhất: toy_car 0,683; mouse 0,727; phone 0,777. Cao nhất: box 0,900.
- LOCATION sai gần như chỉ vì không phát hiện được vật (9,3%); khi đã phát hiện thì đúng vùng 98,9%.
- Giả định: mỗi (ảnh, lớp) một câu COUNT và một câu EXIST, mỗi ảnh một câu LIST; vùng trái/giữa/phải chia đều 320 px làm ba; LOCATION chỉ chấm lớp có đúng 1 vật và lấy box score cao nhất.

Hình: `figs/C_final_sim.png`.

### 1.6 Dữ liệu (train + val, 6.000 ảnh, 38.774 vật)

- 6,46 vật/ảnh, không có ảnh rỗng, 7 lớp cân bằng (5.121 đến 5.798 vật). Cảnh rất đông: 35% ảnh có từ 8 vật trở lên.
- Vùng trái/giữa/phải: 32,2% / 35,7% / 32,2%, đều ở mọi lớp. 3,6% vật có tâm cách ranh giới vùng dưới 8 px.
- Chồng lấn: 55,5% GT có chạm GT khác, 2,4% có IoU > 0,3; 0,37% số cặp có IoU > 0,3.
- Nhãn sạch: không có box ngoài ảnh, diện tích 0, class lạ hay dòng trùng; chỉ 1 cặp box cùng lớp có IoU > 0,9.
- Không rò rỉ val: không ảnh val nào trùng hoặc gần trùng ảnh train (dHash 256 bit, gần nhất cách 26 bit; phân bố khoảng cách val→train giống train→train).
- Độ sáng ảnh train và val như nhau (143,3 so với 143,9). mouse và phone là vật tối (mức xám trung vị 110 và 106) và nổi rõ trên nền; toy_car, bottle, box có tương phản với nền thấp (trung vị 11–14 mức xám).

## 2. Top 5 phát hiện, xếp theo mức mAP có thể tăng

Mức tăng ghi ở mỗi mục là ước lượng của tôi từ số liệu trên, chưa được kiểm chứng bằng thí nghiệm.

### Phát hiện 1 – Vật nhỏ là nguyên nhân chính làm mouse và toy_car thấp (ước lượng +1,5 đến +3 điểm mAP)

**Bằng chứng**
- 76,6% mouse và 77,5% toy_car có cạnh ngắn dưới 16 px ở 160×160; 10,4% và 15,4% dưới 8 px. Trung vị cạnh ngắn: mouse 12,0 px, toy_car 11,5 px (`figs/A2_short_side_cdf.png`).
- Trong cùng nhóm kích thước, hai lớp này không kém các lớp khác. Nhóm 8–16 px: mouse 0,861, toy_car 0,847, so với cup 0,815, phone 0,801, box 0,800. Nhóm 16–32 px: mouse 0,976, toy_car 0,962 (`figs/B4_class_x_size.png`).
- Trần recall: 7,6% mouse và 8,7% toy_car không có box cùng lớp nào đạt IoU 0,5 kể cả ở score 0,001. Với 6,2% và 7,0% thì ngay cả box thô của mọi ô lưới cũng không đạt, tức mô hình không "nhìn thấy" vật.
- Gần như toàn bộ mouse (98%) và toy_car (95%) chỉ do head stride 8 đảm nhận.

**Nguyên nhân khả dĩ:** ở stride 8, một vật 8–12 px chỉ chiếm 1 đến 1,5 ô lưới; phép kéo giãn còn ép chiều ngang xuống 0,5 lần.

**Thí nghiệm (đổi 1 thứ):** `EDGE_IMGSZ=192`, giữ nguyên mọi thứ khác (số tham số vẫn 194.008).
- Ngoại suy từ đường recall theo số pixel: recall @0,25 toàn bộ 0,880 → 0,914; mouse 0,825 → 0,875; toy_car 0,777 → 0,845. Tỉ lệ vật dưới 8 px giảm từ 5,5% xuống 2,1%. Phép ngoại suy giả định quan hệ recall–pixel giữ nguyên khi train lại.
- Số liệu đánh giá: mAP50 INT8, AP mouse và toy_car, recall của nhóm < 8 px và 8–16 px, và thời gian suy luận trên ESP32-S3 (số phép tính tăng khoảng 1,44 lần).

### Phát hiện 2 – Vật nhỏ nằm sát hoặc bị vật khác che là nơi mất điểm định vị (ước lượng +1 đến +2 điểm mAP)

**Bằng chứng**
- Bảng kích thước × chồng lấn ở mục 1.4. Riêng toy_car: đứng riêng 0,957, chạm nhẹ 0,674, chồng lấn 0,552. mouse: 0,916 → 0,714 → 0,625.
- Recall giảm theo số vật trong ảnh: 1–4 vật 0,937; 7–8 vật 0,872; từ 9 vật 0,842.
- Lỗi Loc là loại lớn nhất (+3,32), và AP@IoU0,3 cao hơn AP@IoU0,5 tới 2,4 điểm: mô hình có thấy vật nhưng box lệch.
- `figs/B7_fn_toy_car.png` và `figs/B7_fn_mouse.png`: phần lớn FN là xe nằm cạnh xe khác, nấp sau hộp, hoặc kẹp giữa chai và cốc; nhiều ca có một box đỏ trùm lên hai vật.

**Nguyên nhân khả dĩ:** đặc trưng stride 8 chỉ có 48 kênh ở `p3` và không đủ phân giải để tách hai vật nhỏ kề nhau. Ảnh che khuất trong train có sẵn nhưng vật bị che vẫn ít pixel.

**Thí nghiệm (đổi 1 thứ):** tăng kênh stage `p3` từ 48 lên 64, bù bằng giảm `p5` từ 96 xuống mức vừa đủ để vẫn ≤ 200.000 tham số.
- Số liệu đánh giá: ΔmAP của lỗi Loc trong phân rã TIDE, recall của ô "8–16 px, chạm nhẹ" và "8–16 px, chồng lấn", AP@IoU0,75.

### Phát hiện 3 – Nhầm lớp trong nhóm vật tối và gọn: phone, mouse, toy_car (ước lượng +1 đến +2 điểm mAP)

**Bằng chứng**
- Lỗi Cls: +2,82 toàn bộ; toy_car +4,74, phone +4,12, mouse +3,38.
- Ở score ≥ 0,25: toy_car có 78 FP loại Cls, trong đó 31 nằm trên GT phone và 21 trên GT mouse. mouse có 54, trong đó 27 trên phone và 15 trên toy_car.
- Ma trận nhầm lẫn (`figs/B3_confusion.png`) cho thấy số vật bị gán **hẳn** sang lớp khác thì ít (mouse → toy_car 13, phone → toy_car 13). Phần lớn lỗi Cls là box lớp sai **thêm vào** trên một vật đã được nhận đúng.
- `multi_label=False` không giúp mAP (0,903 so với 0,909 ở cùng NMS IoU 0,6).

**Nguyên nhân khả dĩ:** ở 10–15 px, ba lớp này đều là khối tối, gọn; trọng số loss phân lớp `W_CLS` hiện là 0,066, nhỏ so với box và obj.

**Thí nghiệm (đổi 1 thứ):** tăng `W_CLS` lên 3 lần (0,066 → 0,2).
- Số liệu đánh giá: ΔmAP của lỗi Cls, số FP Cls của toy_car và mouse ở score ≥ 0,25, AP phone/mouse/toy_car, và độ chính xác LIST ở chung kết (box lớp sai làm đếm thừa).

### Phát hiện 4 – Tinh chỉnh hậu xử lý cho Kaggle có trần thấp (đo được tối đa +0,22 điểm mAP)

**Bằng chứng**
- Dupe +0,37 và Bkg +0,22 là toàn bộ phần hậu xử lý có thể lấy lại, về lý thuyết.
- Quét NMS IoU trên val với INT8: 0,5 → 0,9110; 0,45 → 0,9106; 0,55 → 0,9104; hiện tại 0,6 → 0,9088; 0,7 → 0,9013.
- bottle là lớp có nhiều box trùng nhất (46 ở score ≥ 0,25, Dupe +0,81): vật cao hẹp sinh hai box xếp dọc có IoU dưới 0,6.

**Thí nghiệm (đổi 1 thứ):** đổi `KAGGLE["iou"]` từ 0,6 xuống 0,5 và nộp lại, không cần train.
- Số liệu đánh giá: mAP50 INT8 trên val (kỳ vọng +0,2 điểm, tức khoảng +0,15 điểm Kaggle) và điểm public LB. Mức tăng này chọn trên chính val nên có thể nhỏ hơn trên test.

### Phát hiện 5 – Train trên toàn bộ dữ liệu: lợi nhỏ và không đo được tại chỗ (ước lượng dưới +0,5 điểm mAP)

**Bằng chứng**
- mAP val tăng rất chậm ở nửa sau: epoch 70 là 0,9002, epoch 120 là 0,9094 (+0,9 điểm trong 50 epoch).
- Val không rò rỉ và cùng phân phối với train, nên thêm 600 ảnh (11%) là thêm dữ liệu cùng loại.
- Lỗi còn lại tập trung ở vật nhỏ và cảnh đông (phát hiện 1 và 2), là giới hạn về phân giải và dung lượng mô hình hơn là thiếu dữ liệu.

**Thí nghiệm (đổi 1 thứ):** `--val-frac 0` với đúng cấu hình đã chọn, làm sau cùng.
- Số liệu đánh giá: chỉ còn public LB, vì không còn val. So với bản nộp cùng cấu hình có val.

### Những giả thuyết bị loại

- **Xung đột gán target:** chỉ 0,10% GT mất hết ô target; mouse 0,02%, toy_car 0,04%. Tỉ lệ GT có ô bị ghi đè là 5,9% toàn bộ nhưng chỉ 1,0% ở mouse và 2,0% ở toy_car (`figs/A5_assign_conflict.png`). Đổi cách gán target không giải quyết được vấn đề của hai lớp này.
- **Lượng tử hóa:** float và INT8 gần như trùng nhau, không cần QAT.
- **Nhãn bẩn, val rò rỉ, lệch vùng trái/giữa/phải:** đều không có.

## 3. Đối chiếu với kế hoạch hiện tại

| hạng mục kế hoạch | kết luận | căn cứ |
|---|---|---|
| Tune hậu xử lý | **Phản bác một phần** cho Kaggle, **ủng hộ** cho chung kết | Phát hiện 4: tối đa +0,22 điểm mAP. Với chung kết thì đáng làm: NMS IoU 0,3 và `multi_label=False` đưa COUNT từ 0,799 lên 0,813; thêm NMS chéo lớp đưa LIST từ 0,400 lên 0,437. |
| Input 192×192 | **Ủng hộ mạnh**, nên làm trước | Phát hiện 1 và 2: kích thước vật là yếu tố chi phối recall, và 46,5% vật đang dưới 16 px. |
| Train lại `--val-frac 0` | **Ủng hộ yếu**, làm sau cùng | Phát hiện 5: lợi nhỏ, và mất luôn thước đo val. |

Thứ tự đề xuất: (1) đổi NMS IoU của `KAGGLE` thành 0,5 và nộp; (2) train 192×192 có val; (3) trên nền cấu hình thắng, thử lần lượt phát hiện 2 và 3; (4) cuối cùng mới `--val-frac 0`.

## 4. Rủi ro cho chung kết trên OV7670 thật

- **Khoảng cách ảnh dựng và ảnh thật.** Ảnh train là cảnh dựng (render) sạch nhiễu. Không có ảnh OV7670 nào để đo, nên mọi con số trong báo cáo có thể lạc quan khi lên camera thật. Đây là rủi ro lớn nhất và báo cáo này không định lượng được.
- **Vật nhỏ.** Recall của vật dưới 8 px chỉ 0,44. Trên OV7670, nhiễu và mờ sẽ làm vật 8–16 px xử sự như vật dưới 8 px. toy_car và mouse sẽ là hai lớp trả lời sai nhiều nhất ở cả COUNT, EXIST và LOCATION.
- **Đếm sai khi vật nằm sát nhau.** COUNT đúng 84,7% khi lớp có 1 vật nhưng chỉ 63,7% khi có 2 vật. Sai chủ yếu là đếm thiếu (13,5%). Ngưỡng conf 0,35 đã ở gần đỉnh của đường COUNT, nên không còn dư địa từ việc chỉnh conf; ngưỡng riêng từng lớp cũng chỉ thêm 0,3 điểm.
- **LIST rất dễ sai.** Một câu LIST đúng đòi hỏi đếm đúng cả 7 lớp; với khoảng 6,5 vật/ảnh thì chỉ 40% ảnh đạt. Nếu cảnh chung kết ít vật hơn, con số này sẽ cao hơn.
- **Box lớp sai chồng lên vật thật.** Với `multi_label=True`, một vật có thể ra hai lớp. Điều này gây đếm thừa (6,6%) và báo có vật không tồn tại (3,8% số câu EXIST với lớp vắng mặt).
- **LOCATION.** Khi đã phát hiện vật thì đúng vùng 98,9%, nên rủi ro nằm ở phát hiện chứ không ở tọa độ. 3,6% vật có tâm cách ranh giới vùng dưới 8 px; định nghĩa ranh giới thật của ban tổ chức chưa rõ.
- **Ánh sáng.** Chỉ 0,2% ảnh train có độ sáng trung bình dưới 60; mô hình chưa gặp cảnh tối. toy_car, bottle, box vốn đã ít tương phản với nền nên sẽ chịu ảnh hưởng trước.

## Phụ lục – Intent (chỉ dùng `intent_train.csv`)

- 6.000 câu, 5 nhãn cân bằng tuyệt đối (1.200 câu mỗi nhãn), không có câu trùng hay nhãn mâu thuẫn.
- Độ dài sau `normalize`: trung vị 11 token, lớn nhất 21. Không câu nào bị cắt ở `max_len = 24`.
- Từ vựng đóng: chỉ 261 từ, không có từ nào xuất hiện đúng 1 lần. Khi chia 5 fold theo khuôn câu, **tỉ lệ OOV giữa các fold là 0%**.
- CV accuracy 1,0; margin thấp nhất 0,745; không câu nào có margin dưới 0,5.

**Điểm yếu tiềm ẩn**
- **CV = 1,0 không nói gì về từ lạ.** Vì không fold nào có OOV, CV chưa từng thử mô hình với một từ chưa gặp. Chia theo khuôn câu ở đây gần như chia ngẫu nhiên (4.431 khuôn trên 6.000 câu, mọi câu LIST và OUT_OF_SCOPE là một khuôn riêng).
- **Mô hình dựa vào tên vật để tách COUNT/EXIST khỏi OUT_OF_SCOPE.** Thay tên vật bằng `<UNK>`: 2,8% câu COUNT và 2,9% câu EXIST bị đẩy sang OUT_OF_SCOPE. Hai câu margin thấp nhất đều là "co bao nhieu cai o trong anh" (OUT_OF_SCOPE, hỏi về vật ngoài 7 lớp).
- **OUT_OF_SCOPE nhạy với nhiễu nhất.** Bỏ 1 từ: OUT_OF_SCOPE còn 98,4% (các nhãn khác ≥ 99,8%). Thay 30% số từ bằng `<UNK>`: toàn bộ còn 97,8%, OUT_OF_SCOPE 94,7%, COUNT 97,2%.
- Hệ quả thực tế: một cách gọi tên vật không có trong `OBJECT_SYNONYMS` sẽ thành `<UNK>` và có thể kéo câu hợp lệ sang OUT_OF_SCOPE.

Hình: `figs/D_intent.png`.
