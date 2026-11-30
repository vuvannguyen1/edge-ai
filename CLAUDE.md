# Edge AI Challenge 2026 – Lần 2 (CLB Pioneer)

## Bối cảnh
Vòng loại trên Kaggle. Hai bài toán, nộp chung 1 file `submission.csv`:
1. **Object detection** – 7 lớp (xem `classes.txt`): 0 bottle, 1 cup, 2 phone, 3 book, 4 mouse, 5 box, 6 toy_car. Metric: mAP@0.5. Trọng số 70%.
2. **Intent TextCNN** – phân loại câu hỏi tiếng Việt (thường không dấu) vào 5 nhãn: COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE. Metric: Accuracy. Trọng số 30%.

Điểm = 0.7 × mAP50×100 + 0.3 × Acc×100.

## Ràng buộc triển khai (bắt buộc để vào chung kết – ESP32-S3 N16R8 + OV7670)
- Ảnh nguồn 320×240. Input detection mỗi chiều ≤ 320×240, khuyến nghị 96×96 / 128×128 / 160×160.
- Detection: TFLite INT8, **≤ 200.000 tham số**, file ≤ 1,5 MB, 1 lần suy luận/ảnh, không ensemble, không TTA.
- Intent: TextCNN INT8 chạy TFLite Micro, file ≤ 1,5 MB. Không được thay hoàn toàn bằng luật từ khóa.
- Chỉ dùng toán tử TFLite Micro hỗ trợ.
- Chung kết: LOCATION trả "ben trai" / "o giua" / "ben phai" theo tâm bounding box.

## Cấu trúc dữ liệu
```
train/images/   train/labels/   test/images/
classes.txt  intent_train.csv  intent_test.csv  sample_submission.csv
```

## Định dạng submission
`task_type,sample_id,prediction`
- DETECTION: prediction là chuỗi JSON `[{"class_id":0,"score":0.91,"bbox":[x_min,y_min,x_max,y_max]}]`, tọa độ **pixel trên ảnh gốc**, `[]` nếu không có vật; tối đa 100 box/ảnh.
- INTENT: prediction là 1 nhãn intent.
- Mỗi sample_id đúng 1 lần, khớp chính xác tập test.

## Quy tắc làm việc
- **KHÔNG BAO GIỜ sửa, xóa, đổi tên file trong `train/`, `test/` và các file csv/txt gốc.** Chỉ đọc.
- Code EDA đặt trong `eda/`, hình và bảng xuất ra `eda/outputs/`.
- **Không dùng tập test để gán nhãn, pseudo-label hay huấn luyện** (vi phạm thể lệ). Với test chỉ được xem thống kê ảnh/văn bản (kích thước, độ sáng, độ dài câu, từ vựng) để so sánh phân phối.
- Mọi dữ liệu ngoài / trọng số pretrained phải ghi lại vào `DECLARATIONS.md`.
- Python, dùng pandas, numpy, matplotlib, Pillow/opencv. Cố định seed.
- Trả lời và chú thích bằng tiếng Việt.
