# Khai báo dữ liệu ngoài và trọng số pretrained (detection)

Model intent khai báo ở repo intent riêng (`github.com/Merlin-0109/edge_ai`). `runs/intent_v4_last/` chỉ là bản sao model intent chung kết
(checkpoint `last_v2_compatible.pt` của repo đó, có pretrained MASSIVE) để xuất firmware từ repo này.

Theo thể lệ Edge AI Challenge 2026 lần 2: mọi dữ liệu ngoài và trọng số pretrained phải được ghi lại ở đây.

## Dữ liệu ngoài

| # | Bộ dữ liệu | Nguồn | Nội dung | Dùng để làm gì |
|---|---|---|---|---|
| 1 | Edge AI v2 (Roboflow, xuất 24/11/2026) | Ảnh tự chụp và tự gán nhãn; `universe.roboflow.com/phans-workspace-ennjf/edge-ai-wijq1/dataset/2`, giấy phép CC BY 4.0 | 1.484 ảnh thật 320x240, đủ 7 lớp; thứ tự lớp được đổi sang `classes.txt` bằng `pipeline/tools/convert_roboflow.py` (bỏ 3 box cạnh ngắn < 4 px) | Train detection ở Việc 13 (`v13_*`, trộn với `train/`) và Việc 14 (`v14_*`, chỉ ảnh thật, nối tiếp `v13_big_full`), cùng Việc 15 (`v15_*`, đối chứng). Các bản nộp **trước** Việc 12 không dùng dữ liệu ngoài. |
| 2 | Ảnh OV7670 tự chụp (từ 26/11/2026) | Đội tự chụp bằng camera OV7670 + ESP32-S3 qua `pipeline/loop/studio.py`; nhãn do detector đề xuất rồi người sửa tay | Ảnh 320x240 + nhãn YOLO 7 lớp trong `external/ov7670/{train,valid}`; từ 28/11/2026 valid chọn theo vật (vật giữ riêng không chụp cho train, tên vật ghi ở `external/ov7670/meta.jsonl`), trước đó cứ 5 ảnh lưu thì 1 ảnh vào valid | Fine-tune detection cho chung kết (`runs/loop/rNN`, `pipeline/loop/train_round.py`), trộn với ảnh thực ở dòng 1. Không phải ảnh của BTC hay ảnh chụp tại buổi thi. |
| 3 | COCO 2017 (train2017 + val2017) | `cocodataset.org`; nhãn `annotations_trainval2017.zip` (CC BY 4.0), ảnh Flickr theo giấy phép từng ảnh (cocodataset.org/#termsofuse) | Chỉ giữ 5 lớp trùng BTC: bottle, cup, cell phone→phone, book, mouse; bỏ mọi nhãn khác và ảnh có box crowd. Cắt 4:3, resize 320x240 bằng `pipeline/tools/build_coco_oi.py` → `external/coco_oi7`, gộp và chia lại train/valid 8/2 bằng `pipeline/tools/merge_split.py` → `external/general7` (10.036 / 2.533 ảnh; nguồn, id, url từng ảnh trong `manifest.csv`) | Việc 16 (`notebooks/train_viec16_server.ipynb`): pretrain detection tổng quát `v16_gen` nối tiếp `v14_real`, rồi fine-tune `v16_ft` trên ảnh thực (dòng 1) + OV7670 (dòng 2), cả hai trộn 30% ảnh BTC `train/` bằng double loss. general7 valid dùng để đo khả năng nhận vật lạ. |
| 4 | Open Images V7 (train, validation, test) | `storage.googleapis.com/openimages/web/` ; nhãn CC BY 4.0, ảnh CC BY 2.0 | Bottle, Coffee cup/Mug→cup, Mobile phone→phone, Book, Computer mouse→mouse, Box→box; toy_car suy ra từ box "Toy" trùng box Car/Vehicle/Truck (IoU ≥ 0,5) hoặc ảnh có nhãn cấp ảnh Toy vehicle/Model car/Radio-controlled car. Bỏ mọi nhãn khác, box nhóm và hình vẽ. Cùng script, cùng thư mục với dòng 3 | Như dòng 3. |

Không dùng `test/` hay `intent_test.csv` để train, gán nhãn hay pseudo-label.

## Trọng số pretrained

**Không dùng.** Model detection chung kết **r10** (198.196 tham số) được khởi tạo ngẫu nhiên và train từ đầu, không dùng
trọng số pretrained, teacher hay distillation. Chuỗi trọng số (`init_weights` trong `train_meta.json` của từng bước):
`g_s4_p3` (khởi tạo ngẫu nhiên, train trên `train/` của BTC) → `v9_ft_g` → `v13_big_full` → `v14_real` → `v16_gen` →
`v16_ft` → `r06` → `r07` → `r09` → `r10`. Mỗi bước chỉ train tiếp trọng số do đội tự train ở bước trước.
