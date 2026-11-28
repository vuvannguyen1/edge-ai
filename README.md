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

```
python pipeline/tools/export_firmware.py --det runs/loop/r10/det_int8.tflite \
    --intent <intent_int8.tflite từ repo intent> --out <firmware>/main/models
```

Sinh `det_model.cc/.h` (model detection), `vocab.h` (ngưỡng theo lớp, hệ số box) cùng các file của model intent.

## Cấu trúc

- `pipeline/det/`: model, loss, dữ liệu, train (`train_det.py`), xuất INT8 (`export_det.py`), đánh giá, chọn ngưỡng
- `pipeline/loop/`: vòng lặp chụp OV7670 → gán nhãn (`studio.py`) → train (`train_round.py`)
- `pipeline/tools/`: dựng general7 từ COCO/Open Images, chuyển nhãn Roboflow, xuất firmware
- `notebooks/train_viec16_server.ipynb`: notebook train detection (v16_gen → v16_ft → INT8); `run_notebook.py` chạy notebook trong terminal
- `DECLARATIONS.md`: dữ liệu ngoài và trọng số pretrained

Dữ liệu không nằm trong repo (xem `DECLARATIONS.md` và link Drive trong form nộp bài). Cài thư viện: `pip install -r requirements.txt`.
