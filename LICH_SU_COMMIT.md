# Lịch sử commit (repo phát triển, trước khi dọn)

Các nhánh `master`, `viec16-dev`, `server-viec16` không đẩy lên GitHub vì có commit chứa ảnh `train/` của BTC và dữ liệu COCO / Open Images. File này giữ lại nội dung các commit (cũ nhất trước). Chỉ liệt kê số file thay đổi, không có danh sách file.

## 893bc75a  2026-11-11 15:09

init


_1 file changed, 35 insertions(+)_
## 089e483a  2026-11-14 00:50

snapshot truoc khi sua 14/11

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_151 files changed, 43502 insertions(+)_
## 1f6705ee  2026-11-14 00:51

Viec 0: xoa pipeline/pipeline, summary ghi git_commit/argv/imgsz, teacher mac dinh teacher_resume

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_23 files changed, 33 insertions(+), 1177 deletions(-)_
## 70eb7a6d  2026-11-14 00:58

Viec 1: intent augmentation OOS (khuon trong pham vi + vat ngoai 7 lop), do cv_comp_*, ghi runs/intent_v2

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_4 files changed, 145 insertions(+), 28 deletions(-)_
## 926a8121  2026-11-14 01:07

Viec 1: ket qua runs/intent_v2 (cv_acc 1.0, cv_comp 1.0/1.0/1.0, test 20% moi nhan)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_2 files changed, 294 insertions(+)_
## 930e89c4  2026-11-14 01:15

Viec 2: test_kd_equiv.py (kd_weight=0 phai trung train thuong, --buggy tai hien loi cu), cell notebook kd_w0_fix

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 158 insertions(+), 6 deletions(-)_
## 344e3c9d  2026-11-14 06:01

Viec 2: ket qua runs/kd_w0_fix (ep5 0.380, ep10 0.658, INT8 0.656) - duong distill dung

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 82 insertions(+)_
## 37fb1672  2026-11-14 06:04

Viec 3: KAGGLE iou 0.6 -> 0.5, them eval_tflite.py (chi doc)

det_torch_base: iou 0.5 = 0.6 = 0.92649 (khong tang); det_194k: 0.9088 -> 0.9110.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_2 files changed, 62 insertions(+), 1 deletion(-)_
## b9c54788  2026-11-14 09:51

Viec 4: input 4:3 cho detection (EDGE_IMGSZ=WxH)

- common.py: _parse_imgsz, DET_W/DET_H/DET_K/SX/SY, IMGSZ_STR; bo DET_IN khoi pipeline/
- model/loss/post/data/teacher: luoi gh x gw rieng tung truc, BASE va SIZE_RANGES theo DET_K,
  W_OBJ theo dien tich input, bias obj log(3/((H/s)(W/s)))
- teacher.py: giu UpSampling2D (luoi /16 luon dung 2x luoi /32 vi EDGE_IMGSZ chia het 16),
  Resizing chi la du phong -> 160 giong het ca khoi tao ngau nhien
- train_det/train_teacher: --init-weights; summary ghi imgsz "WxH"
- export_det/eval_tflite/tune_post/make_submission: kiem tra kich thuoc input khop EDGE_IMGSZ
- tune_post: moc "hien tai" lay tu KAGGLE thay vi co dinh iou 0.6
- test_roundtrip.py moi: target -> decode o 160, 256x192, 320x240
- nbrun.run(imgsz=...) -> EDGE_IMGSZ; notebook them IMGSZ, cell chay thu 1 epoch 320x240

Nghiem thu (CPU):
1. EDGE_IMGSZ=160 eval_tflite det_torch_base: 0.9265, AP tung lop trung Viec 3.
   Them: md5 preprocess/augment/encode/DetSeq/khoi tao student+teacher/loss/kd loss/decode
   o 160 trung HEAD.
2. 320x240: 194,008 tham so, dau ra (30,40,12) (15,20,12).
3. test_roundtrip: 331/331 box IoU 1.0 o ca 3 kich thuoc; phep thu bat duoc loi dao truc
   (thu co y tren ban sao).
4. Chay thu 1 epoch: nguoi dung chay (cell 2d train_det.ipynb). Export INT8 mo hinh chua train
   o 320x240 va 256x192: dung 4 toan tu cho phep, 281.6 KB.
5. teacher 320x240: input (480,640,3), dau ra (30,40,12) (15,20,12) trung student.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_19 files changed, 703 insertions(+), 102 deletions(-)_
## 7c6088b6  2026-11-14 10:12

Viec 4: ket qua chay thu 1 epoch 320x240 (runs/smoke_320x240: 194008 tham so, 4 toan tu, 303 KB)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 65 insertions(+)_
## 578e6d01  2026-11-14 11:04

train_det: batch do val giam theo dien tich input + tra bo nho GPU sau khi do

Run det_320x240: batch 64 luc do val o 320x240 lam VRAM 4 GB tran sang RAM (shared 1,7 GB),
tu epoch 6 cham 10 lan (4 s/buoc). 160 van giu batch 64 nen ket qua khong doi.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 12 insertions(+), 6 deletions(-)_
## edb4c85d  2026-11-14 20:32

Run C: student 320x240, 120 epoch, khong teacher (val float 0.9687, INT8 0.9675; 160 cu 0.9265)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 391 insertions(+)_
## dbc27557  2026-11-14 20:45

Viec 5: cell notebook teacher 640x480 + distill 320x240 (chay thu 5a/5b truoc), in dinh bo nho GPU vao log va summary

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 568 insertions(+), 361 deletions(-)_
## 0cb5c95e  2026-11-14 21:35

Viec 5: --teacher-chunk cho distill (teacher 640x480 chay tung nhom anh, tranh tran VRAM); teacher batch 3

Do tren GTX 1650: distill batch 16 goi ca batch teacher -> 10,6 GB, 20 s/step; chunk 2 -> 2,9 GB, 0,92 s/step
(lech 2e-5). Teacher train batch 4 -> 1,6 s/step (tran), batch 3 -> 0,47 s/step. test_kd_equiv o 160 van DAT.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_2 files changed, 420 insertions(+), 17 deletions(-)_
## d0379843  2026-11-15 09:12

Viec 5: teacher 640x480 (runs/teacher_320x240: val mAP50 0.9927 o epoch 10, batch 3, 15 epoch, 291 phut) + ket qua chay thu 5a/5b

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>


_5 files changed, 269 insertions(+)_
## 7e85e37c  2026-11-15 09:19

Viec 5: --no-export (train o Kaggle, export INT8 o may tu train_meta.json), run_meta doc GIT_COMMIT khi khong co .git

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>


_4 files changed, 19 insertions(+), 3 deletions(-)_
## b4759dd0  2026-11-15 09:20

Viec 5: notebook Kaggle cho distill (kaggle_viec5.ipynb), make_kaggle_zip.py, cell 5e export o may

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>


_3 files changed, 427 insertions(+), 5 deletions(-)_
## 2b11a2dc  2026-11-15 09:21

Viec 5: cell 5e (export INT8 o may cho run distill train tren Kaggle)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>


_1 file changed, 30 insertions(+)_
## 68dc7b56  2026-11-15 14:15

Viec 5: distill 320x240 tren Kaggle T4 (60 epoch tu run C): float 0.9705, INT8 0.9676 (run C 0.9675) - loi trong muc nhieu

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_7 files changed, 267 insertions(+)_
## f308f20c  2026-11-15 14:23

Viec 6: --arch p3,p4,p5 va --w-cls-mul (mac dinh giu nguyen run C), notebook Kaggle 2 thi nghiem, cell export o may

v6_wcls3: W_CLS x3. v6_p3_64: p3 48->64, p4 80->64 (198.728 tham so; chi giam p5 khong du <= 200k nen giam p4).
Kiem: build_model mac dinh trung trong so HEAD, phan cls cua loss x3.000, smoke 64,64,96 export 4 toan tu.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_6 files changed, 598 insertions(+), 18 deletions(-)_
## 599e12b7  2026-11-15 14:55

make_submission: --nms-iou de thu nguong NMS khi nop (mac dinh van theo KAGGLE)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 4 insertions(+), 1 deletion(-)_
## e2d1a3fe  2026-11-15 15:08

Viec 7: head stride 4 cho vat nho (EDGE_STRIDES=4,8,16), notebook Kaggle

- Muc s4 cong them (luoi 80x60, 32 kenh), muc 8/16 giu nguyen; 199.716 tham so; vat <= 48 px gan ca s4 va s8.
- BALANCE s4 = 16 (theo so o), NL = so muc; decode suy stride tu kich thuoc luoi (export/submission khong can bien moi).
- Kiem: test_roundtrip 5 cau hinh DAT; mac dinh 8,16 trung md5 voi 599e12b (batch, init, forward, loss);
  run C INT8 van 0.9675; chay thu 2 epoch s4 export 318 KB, 4 toan tu.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_10 files changed, 293 insertions(+), 34 deletions(-)_
## 784ca2f4  2026-11-15 22:40

Viec 7: them run v7_s4_p3 (head stride 4 + p3 64, p4 64, p5 72: 198.196 tham so) chay truoc v7_s4

Viec 6: v6_p3_64 float 0.9708 (run C 0.9687), v6_wcls3 0.9642 (bo).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_2 files changed, 8 insertions(+), 2 deletions(-)_
## 365102d0  2026-11-15 22:49

Viec 6: v6_p3_64 INT8 0.9713 (run C 0.9675, kd 0.9676) - thang; v6_wcls3 INT8 0.9625 - bo

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_6 files changed, 790 insertions(+)_
## c2bb32af  2026-11-16 15:17

Ban cuoi (run G): notebook Kaggle train v7_s4_p3 tren toan bo du lieu + cell export/nop o may

v7_s4_p3 (Viec 7) val float 0.9793 (v6_p3_64 0.9708, run C 0.9687). Da chay thu duong --val-frac 0 -> export (last.keras).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_2 files changed, 191 insertions(+)_
## 7049bd76  2026-11-16 18:20

Viec 7: v7_s4_p3 INT8 0.9770 (iou 0.6: 0.9776), v7_s4 INT8 0.9736 (run C 0.9675, v6_p3_64 0.9713)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_6 files changed, 790 insertions(+)_
## a32272b5  2026-11-16 18:31

DECLARATIONS: ghi ro ban nop Viec 7 (v7_s4_p3, g_s4_p3) khong dung teacher/pretrained

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 1 insertion(+), 1 deletion(-)_
## 876ab1e2  2026-11-16 19:26

Ban cuoi G: g_s4_p3 (v7_s4_p3 tren toan bo du lieu), INT8 198.196 tham so, 4 toan tu; submission_final_g.csv

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 144 insertions(+)_
## 5465017b  2026-11-16 19:31

Viec 8: --arch p3,p4,p5,s4 (do rong head stride 4, mac dinh 32), notebook Kaggle 2 run head s4 48/64 kenh

v8_s4w48: 64,64,64,48 (199.732); v8_s4w64: 64,64,48,64 (199.700). Mac dinh khong doi (md5 init/forward trung; 64,64,72 == 64,64,72,32).
Chay thu 1 epoch + export ca hai: 4 toan tu, 322-323 KB.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_4 files changed, 235 insertions(+), 6 deletions(-)_
## 2ccd297c  2026-11-16 22:59

Viec 9: --aug-light (fine-tune augment nhe), cham val du moi muc dau ra (truoc bo sot s16 khi co head s4), notebook Kaggle kiem chung tren v7_s4_p3 roi ap cho G

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_4 files changed, 240 insertions(+), 22 deletions(-)_
## 390274a9  2026-11-17 08:19

Viec 9: fine-tune augment nhe. v9_ft_v7 INT8 iou 0.6: 0.9786 (v7_s4_p3 0.9776); v9_ft_g INT8 198.196 tham so, 4 toan tu; submission_final_g_ft.csv

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_9 files changed, 307 insertions(+), 1 deletion(-)_
## e981c14a  2026-11-17 08:29

Viec 10: distill cho mo hinh co head s4 (s8/s16 hoc theo teacher, s4 chi nhan that), notebook Kaggle fine-tune co distill noi tiep Viec 9

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 218 insertions(+), 7 deletions(-)_
## 7ea50982  2026-11-17 14:40

Viec 10: fine-tune co distill tu v9_ft_v7 khong thang (val float 0.9800 -> 0.9796), khong chay cho G

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_3 files changed, 125 insertions(+)_
## 8fa9a715  2026-11-17 15:22

gitignore: checkpoints/ (goi checkpoint bai nop)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 3 insertions(+)_
## 0d16cfe1  2026-11-17 15:51

Viec 11: input phong to cho vong loai (toi da 640x480, EDGE_DET_K co dinh he so box), export TFLite float32 (--f32), notebook Kaggle fine-tune 512x384

BTC xac nhan vong loai chi gioi han <=200k tham so, 1 mo hinh, khong TTA/ensemble.
Nap trong so 320x240 vao 512x384: K mac dinh 3.2 -> mAP 0.02 (box phong hai lan), K=2 -> 0.9365.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_8 files changed, 246 insertions(+), 21 deletions(-)_
## 26ee83fd  2026-11-28 11:06

Viec 16: train tren server GPU (pretrain COCO + Open Images, fine-tune anh thuc), requirements.txt

- requirements.txt: thu vien + phien ban dang dung (torch 2.14.1+cu126, keras 3.15.1, tensorflow 2.21.0...)
- notebooks/train_viec16_server.ipynb: v16_gen -> v16_ft, doi chung v16_ctrl, batch 48, cham anh thuc + vat la
- notebooks/kaggle_viec16.ipynb, make_server_pack.py, make_kaggle_zip.py --viec 16
- pipeline/det: double loss --btc-weight (0.7 anh thuc / 0.3 anh BTC), eval_keras.py, tune_class_thresh.py
- pipeline/tools: build_coco_oi.py (COCO + Open Images 7 lop), merge_split.py (gop + chia 8/2)
- pipeline/loop: studio vong lap OV7670 (valid theo vat, deploy theo crc), train_round, model_pkg
- runs/v14_real: trong so khoi tao (last.keras) + nguong theo lop
- DECLARATIONS.md: COCO 2017, Open Images V7

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_32 files changed, 3128 insertions(+), 28 deletions(-)_
## 44684c8e  2026-11-28 11:10

Viec 16: du lieu cho server (general7, anh thuc Roboflow, anh OV7670)

- external/general7: COCO 2017 + Open Images V7, chi 7 lop BTC, 320x240, chia 8/2 (10.036 / 2.533 anh),
  nguon + giay phep tung anh trong manifest.csv (build_coco_oi.py + merge_split.py)
- external/edgeai_v14: anh thuc Roboflow 1.187 / 297 (CC BY 4.0)
- external/ov7670/train: 80 anh OV7670 tu chup, nhan YOLO
Anh BTC train/ khong dua len git (du lieu cuoc thi).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_28268 files changed, 54187 insertions(+)_
## f8904554  2026-11-28 11:17

Viec 16: anh render BTC train/ (6000 anh + nhan) cho server

Dung cho phan 0,3 cua double loss (--btc-weight) va 600 anh val BTC theo doi do quen.
Du lieu cuoc thi: chi luu trong repo private cua doi, khong chia se ra ngoai.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_12000 files changed, 38774 insertions(+)_
## f30ef211  2026-11-28 11:21

Viec 16: notebook server huong dan git clone nhanh server-viec16

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 1 insertion(+), 1 deletion(-)_
## 4303db2b  2026-11-28 11:21

Viec 16: chi file de train tren server (code, notebook, du lieu, trong so khoi tao)

- notebooks/train_viec16_server.ipynb: v16_gen (pretrain COCO + Open Images) -> v16_ft (fine-tune anh thuc + OV7670),
  doi chung v16_ctrl, double loss 0,7 anh thuc / 0,3 anh BTC, batch 48
- pipeline/: 11 file train_det / export_det / eval_keras can
- runs/v14_real: trong so khoi tao + nguong theo lop
- train/: 6000 anh render BTC (du lieu cuoc thi, repo private)
- external/general7 (COCO 2017 + Open Images V7, 7 lop, 8/2), external/edgeai_v14 (anh thuc Roboflow, CC BY 4.0),
  external/ov7670/train (anh OV7670 tu chup)
- requirements.txt

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_40285 files changed, 94529 insertions(+)_
## 66d84fb6  2026-11-28 11:42

Viec 16: chay duoc tren server Python 3.10 (Keras 3.12.4)

- det.model.load_det: file .keras luu bang Keras moi hon (3.15) -> dung lai kien truc tu code, chi nap trong so
  (train_det --init-weights, eval_keras, export_det deu dung). Thu: lech 0,0 ca hai chieu 3.15 <-> 3.12.
- requirements.txt: chon phien ban theo python_version (3.10: keras 3.12.4, numpy 2.2.6...; >= 3.11: nhu may nha)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_5 files changed, 53 insertions(+), 17 deletions(-)_
## 9236dc99  2026-11-28 11:42

Chay duoc tren server Python 3.10 (Keras 3.12.4)

- det.model.load_det: file .keras luu bang Keras moi hon (3.15) -> dung lai kien truc tu code, chi nap trong so
  (train_det --init-weights, eval_keras, export_det). Da thu: lech 0,0 ca hai chieu 3.15 <-> 3.12.
- requirements.txt: chon phien ban theo python_version (3.10: keras 3.12.4, numpy 2.2.6...; >= 3.11: nhu may nha)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_5 files changed, 53 insertions(+), 17 deletions(-)_
## 7b9a4f2a  2026-11-28 11:54

Chay notebook trong terminal (train ngam bang tmux/nohup): notebooks/run_notebook.py

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 46 insertions(+)_
## 089b405f  2026-11-28 11:54

Chay notebook trong terminal (train ngam bang tmux/nohup): notebooks/run_notebook.py

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>


_1 file changed, 46 insertions(+)_
