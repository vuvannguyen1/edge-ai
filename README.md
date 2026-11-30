# Edge AI Challenge 2026 – Lần 2: object detection cho ESP32-S3

Mã huấn luyện, khai báo dữ liệu ngoài và trọng số model **detection** của đội cho Vòng Chung kết.
Firmware thi đấu (nhúng model INT8 dạng `.cc`): https://github.com/vuvannguyen1/edge-ai-firmware.
Model intent nằm ở repo riêng.

## Model chung kết

| Model | File | Tham số | Kích thước INT8 | Ghi chú |
|---|---|---|---|---|
| Detection r10 | `runs/loop/r10/det_int8.tflite` | 198.196 | 326 KB | input 320×240×3 int8, 3 head stride 4/8/16, 7 lớp; ngưỡng theo lớp `runs/loop/r10/class_thresh.json` |

Detection r10 trên 36 ảnh OV7670 valid (vật giữ riêng): mAP50 0,895.

## Chuỗi huấn luyện

Không dùng trọng số pretrained: model được khởi tạo ngẫu nhiên và train từ đầu trên `train/` của BTC,
rồi train tiếp qua các bước dưới đây (xem `DECLARATIONS.md`). Điểm bắt đầu của chuỗi là `runs/v14_real/last.keras`
(do đội tự train, có sẵn trong repo). Mỗi bước nối tiếp trọng số bước trước:

| Bước | Thư mục | Dữ liệu | Cách chạy |
|---|---|---|---|
| v14_real (điểm bắt đầu) | `runs/v14_real` | `train/` BTC + ảnh thực Roboflow | trọng số có sẵn |
| v16_gen | `runs/v16_gen` | general7 (COCO 2017 + Open Images V7, 7 lớp) | `notebooks/train_viec16_server.ipynb` |
| v16_ft | `runs/v16_ft` | ảnh thực + OV7670, double loss 0,7 thực / 0,3 ảnh BTC | `notebooks/train_viec16_server.ipynb` |
| r06 → r07 → r09 → r10 | `runs/loop/rNN` | ảnh thực + ảnh OV7670 tự chụp, gán nhãn qua studio | `pipeline/loop/train_round.py` (20 epoch/vòng, `round.json` ghi init, số ảnh, mAP trước/sau) |

Mỗi thư mục có `last.keras` (trọng số), `train_meta.json` (tham số train), `log.json`; bước có model INT8 thêm `det_int8.tflite`, `summary.json`.

## Xuất sang firmware

Không cần dữ liệu, chỉ cần các file `.tflite` có sẵn trong repo:

```
python pipeline/tools/export_firmware.py --det runs/loop/r10/det_int8.tflite \
    --intent runs/intent_v4_last/intent_slmqa_v2_int8.tflite --out <firmware>/main/models
python pipeline/tools/export_intent_rules.py --out <firmware>/main/models/intent_rules.h
```

Lệnh đầu sinh `det_model.cc/.h` (detection), `textcnn_model.cc/.h` (intent) và `vocab.cc/.h` (từ điển intent, ngưỡng
theo lớp, hệ số box; đọc `summary.json` và `class_thresh.json` cạnh file det). Lệnh sau sinh bảng luật teencode / câu
ngoài phạm vi từ `pipeline/intent/rules.py`. Đã kiểm ngày 30/11/2026: cả 7 file trùng từng byte với `main/models` của firmware.

Model intent `runs/intent_v4_last/` là bản sao để xuất firmware không cần repo khác: IntentSLMQA V4 (194.127 tham số),
checkpoint `last_v2_compatible.pt` lấy từ repo intent (`github.com/Merlin-0109/edge_ai`, nhánh `intent-slm-v4-only`),
chuyển INT8 bằng `pipeline/intent/convert_slmqa.py`.

## Xuất lại INT8 từ trọng số `.keras`

Cần `train/` của BTC (tải từ Kaggle, đặt ở gốc repo) để làm ảnh hiệu chỉnh INT8, cùng `du_lieu_ngoai/` (có sẵn):

```
python pipeline/loop/reexport.py --run runs/loop/r10
```

Script dựng lại `runs/loop/r10/data` (ảnh thực + ảnh OV7670 × `ov_repeat` trong `round.json`) y như lúc train, rồi gọi
`pipeline/det/export_det.py`. Đã kiểm với TensorFlow 2.21.0 / Keras 3.15.1: `det_int8.tflite` ra trùng từng byte
với file đã commit (md5 `30e84aa99748c8030a03a3ea110e3efa`), val mAP50 INT8 trên ảnh BTC 0,9664.

## Cấu trúc

- `pipeline/det/`: model, loss, dữ liệu, train (`train_det.py`), xuất INT8 (`export_det.py`), đánh giá, chọn ngưỡng
- `pipeline/loop/`: vòng lặp chụp OV7670 → gán nhãn (`studio.py`) → train (`train_round.py`), xuất lại INT8 (`reexport.py`)
- `pipeline/intent/`: chuyển checkpoint intent sang INT8 (`convert_slmqa.py`), luật teencode / ngoài phạm vi (`rules.py`)
- `pipeline/tools/`: dựng general7 từ COCO/Open Images, chuyển nhãn Roboflow, xuất firmware, kiểm luật intent
- `notebooks/train_viec16_server.ipynb`: notebook train detection (v16_gen → v16_ft → INT8); `run_notebook.py` chạy notebook trong terminal
- `du_lieu_ngoai/`: ảnh đội tự chụp và tự gán nhãn (Roboflow + OV7670), xem `du_lieu_ngoai/README.md`
- `DECLARATIONS.md`: dữ liệu ngoài và trọng số pretrained

Không có trong repo: `train/` của BTC (tải từ Kaggle) và general7 (COCO / Open Images, dựng lại bằng
`pipeline/tools/build_coco_oi.py` + `merge_split.py`). Cài thư viện: `pip install -r requirements.txt`.

Nhánh `vong-loai`: lưu trữ code, notebook và kết quả thí nghiệm từ vòng loại đến lúc chuẩn bị chung kết.
