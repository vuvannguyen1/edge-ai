# Thêm vào repo edge_ai (nhánh intent-slm-v4-only)

Gói này cho phép đi từ checkpoint intent đến đúng file trong firmware thi đấu (`github.com/vuvannguyen1/edge-ai-firmware`):
`last_v2_compatible.pt` → TFLite INT8 → bảng luật teencode / ngoài phạm vi → so khớp với code C của firmware.
Đã chạy thử trên bản sao sạch của nhánh: INT8 ra đúng crc `92c8a105` (trùng `textcnn_model.cc`),
`intent_rules.h` trùng firmware, C khớp Python 9000/9000 câu.

## 1. Sắp xếp file

1. **Xóa** 3 file đang ở thư mục gốc repo: `rules.py`, `export_intent_rules.py`, `check_intent_rules.py`
   (thiếu file phụ thuộc nên không chạy được ở đó).
2. Chép **nguyên thư mục `pipeline/`** trong gói này vào thư mục gốc repo:

```
pipeline/
  common.py                      chuẩn hóa câu, bảng tên vật 7 lớp + vật ngoài 7 lớp (dùng chung)
  intent/
    __init__.py
    rules.py                     luật: viết lại teencode + ép OUT_OF_SCOPE (nguồn duy nhất của bảng luật)
    convert_slmqa.py             checkpoint .pt (giao diện IntentSLMQA-v2) -> TFLite INT8
    train_intent.py              chỉ để convert_slmqa.py dùng lớp GatherEmbedding
  tools/
    export_intent_rules.py       rules.py -> intent_rules.h cho firmware
    export_firmware.py           .tflite -> textcnn_model.cc + vocab.cc/.h cho firmware
    check_intent_rules.py        so luật C (firmware) với Python
    check_firmware_host.py       hàm bỏ dấu kiểu trình duyệt (check_intent_rules.py dùng)
```

`pipeline/intent/` không đụng thư mục `intent/` sẵn có của repo (các script tự thêm `pipeline/` vào đường dẫn import).

## 2. Lệnh tái lập (chạy từ thư mục gốc repo, cần torch + tensorflow; bước 4 cần gcc)

```
# 1. checkpoint -> INT8 (hiệu chỉnh INT8 chỉ dùng câu train)
python pipeline/intent/convert_slmqa.py --ckpt intent/intent_slm_qa_v4/task_finetune/last_v2_compatible.pt --data data --out runs/intent_v4_last

# 2. INT8 -> file model cho firmware (detection r10 lấy từ repo detection, nhánh detection-r10)
python pipeline/tools/export_firmware.py --det <repo detection>/runs/loop/r10/det_int8.tflite --intent runs/intent_v4_last/intent_slmqa_v2_int8.tflite --out <repo firmware>/main/models

# 3. bảng luật -> firmware
python pipeline/tools/export_intent_rules.py --out <repo firmware>/main/models/intent_rules.h

# 4. kiểm tra luật C của firmware khớp Python
python pipeline/tools/check_intent_rules.py --fw <repo firmware> --data data
```

## 3. Sửa khaibao.md

**a) Mục "Dữ liệu của tác vụ"**: thay 2 dòng đầu bằng

```
- `data/intent_train.csv`: dữ liệu train có nhãn của BTC Edge AI Challenge 2026 – Lần 2 (CLB Pioneer), giữ nguyên bản gốc.
- `data/intent_test.csv`: câu hỏi test của BTC (không nhãn); không dùng để train, chọn checkpoint hay tạo nhãn.
```

**b) Bảng "Đồng bộ giữa ba repository"**: thay bằng

```
| Thành phần | Repository | Bản dùng |
|---|---|---|
| Detector | https://github.com/vuvannguyen1/edge-ai/tree/detection-r10 | `runs/loop/r10/det_int8.tflite` (crc32 c38fc357) |
| Intent | https://github.com/Merlin-0109/edge_ai/tree/intent-slm-v4-only | `last_v2_compatible.pt` → INT8 crc32 92c8a105 |
| Firmware | https://github.com/vuvannguyen1/edge-ai-firmware | nhúng 2 model trên (`det_model.cc`, `textcnn_model.cc`) + `intent_rules.h` |
```

**c) Thêm mục mới** (sau bảng):

```
## Chuyển đổi và luật trong firmware

- `pipeline/intent/convert_slmqa.py`: chuyển `last_v2_compatible.pt` sang TFLite INT8 (hiệu chỉnh chỉ dùng câu train;
  INT8 đúng 100% intent_train.csv, khớp PyTorch 99,95%).
- `pipeline/intent/rules.py`: luật chạy quanh model trong firmware, model vẫn quyết định intent và đối tượng.
  Trước model: viết lại teencode/viết tắt (vd "bn" → "bao nhieu"/"ban", "dt" → "dien thoai", "ko" → "khong").
  Sau model: chỉ ép OUT_OF_SCOPE khi câu hỏi thuộc tính vật (màu, giá, hãng, nặng, pin...) hoặc nhắc vật ngoài 7 lớp
  mà không nhắc vật nào trong 7 lớp. Trên intent_train.csv luật không bắn nhầm câu trong phạm vi nào; danh sách vật
  ngoài 7 lớp một phần rút từ câu OUT_OF_SCOPE của intent_train.csv.
- Kiểm tra C khớp Python: `pipeline/tools/check_intent_rules.py`.
```
