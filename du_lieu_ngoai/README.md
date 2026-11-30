# Dữ liệu ngoài đã dùng để train model detection chung kết (r10)

Chỉ gồm dữ liệu đội tự chụp và tự gán nhãn. Ảnh 320x240, nhãn YOLO `lớp cx cy w h` (chuẩn hóa 0..1),
thứ tự lớp theo `classes.txt`: 0 bottle, 1 cup, 2 phone, 3 book, 4 mouse, 5 box, 6 toy_car.

| Thư mục | Nội dung | train | valid |
|---|---|---|---|
| `roboflow_edgeai_v2/` | Ảnh thật tự chụp, gán nhãn trên Roboflow (`universe.roboflow.com/phans-workspace-ennjf/edge-ai-wijq1/dataset/2`, CC BY 4.0, xuất 24/11/2026); thứ tự lớp đã đổi sang `classes.txt` bằng `pipeline/tools/convert_roboflow.py` | 1.187 | 297 |
| `ov7670/` | Ảnh chụp bằng camera OV7670 + ESP32-S3 (từ 26/11/2026), nhãn do detector đề xuất rồi người sửa tay (`pipeline/loop/studio.py`); valid chọn theo vật giữ riêng, tên vật trong `meta.jsonl` | 129 | 36 |

Dùng trong chuỗi train (repo detection, nhánh `detection-r10`):

- `roboflow_edgeai_v2/train`: train `v14_real`, `v16_ft` và các vòng `r06 → r10`; `valid` dùng để đánh giá.
- `ov7670/train`: fine-tune `v16_ft` và các vòng `r06 → r10` (`pipeline/loop/train_round.py`, lặp ảnh OV x5..x7);
  `ov7670/valid`: chọn ngưỡng theo lớp và chấm mAP từng vòng (r10: mAP50 0,895 trên 36 ảnh).

Không gồm ảnh `train/` của BTC (BTC đã có) và COCO 2017 / Open Images V7 (tải công khai, lọc lại bằng
`pipeline/tools/build_coco_oi.py` + `merge_split.py`, xem `DECLARATIONS.md`).
