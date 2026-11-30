"""Đóng gói những thứ cần để train trên Kaggle -> kaggle_upload/edgeai_viec<N>.zip.

  .venv-tf\\Scripts\\python notebooks\\make_kaggle_zip.py            # Việc 5d (distill): code + 2 file trọng số + split
  .venv-tf\\Scripts\\python notebooks\\make_kaggle_zip.py --viec 6   # Việc 6 (train từ đầu): chỉ code + split

Trong zip:
  pipeline/                         code (không có __pycache__), kèm pipeline/GIT_COMMIT
  weights/teacher_320x240.keras     teacher 640x480 (runs/teacher_320x240/teacher.keras)
  weights/det_320x240_best.keras    student run C để khởi tạo (runs/det_320x240/best.keras)
  ref/split_det_320x240.json        tập val của run C, để kiểm phép chia trên Kaggle giống hệt ở máy
KHÔNG chứa dữ liệu train/test (lấy từ dữ liệu cuộc thi trên Kaggle). Chỉ đọc, không sửa file nào của dự án.
"""
import argparse, subprocess, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = {
    "weights/teacher_320x240.keras": "runs/teacher_320x240/teacher.keras",
    "weights/det_320x240_best.keras": "runs/det_320x240/best.keras",
    "ref/split_det_320x240.json": "runs/det_320x240/split.json",
}
EXTRA9 = {
    "weights/v7_s4_p3_last.keras": "runs/v7_s4_p3/last.keras",
    "weights/g_s4_p3_last.keras": "runs/g_s4_p3/last.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}
EXTRA10 = {                       # Việc 10: fine-tune có distill, nối tiếp từ bản Việc 9
    "weights/v9_ft_v7_last.keras": "runs/v9_ft_v7/last.keras",
    "weights/v9_ft_g_last.keras": "runs/v9_ft_g/last.keras",
    "weights/teacher_320x240.keras": "runs/teacher_320x240/teacher.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}
EXTRA11 = {                       # Việc 11: fine-tune input 512x384 (vòng loại), nối tiếp từ bản Việc 9
    "weights/v9_ft_v7_last.keras": "runs/v9_ft_v7/last.keras",
    "weights/v9_ft_g_last.keras": "runs/v9_ft_g/last.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}

# Việc 12: dùng EXTRA11 (cùng trọng số khởi tạo), thêm ảnh thật tự chụp (external/edgeai_v2_btc), cùng trọng số khởi tạo

EXTRA13 = {                       # Việc 13: ba cỡ mô hình, trộn BTC + ảnh thật
    "weights/v9_ft_v7_last.keras": "runs/v9_ft_v7/last.keras",
    "weights/v9_ft_g_last.keras": "runs/v9_ft_g/last.keras",
    "weights/kd_320x240_best.keras": "runs/kd_320x240/best.keras",
    "weights/det160_best.keras": "runs/det_torch_base/best.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}

EXTRA14 = {                       # Việc 14: train tiếp v13_big_full chỉ trên ảnh thật, chia 8/2
    "weights/v13_big_full_last.keras": "runs/v13_big_full/last.keras",
    "weights/v13_x3_last.keras": "runs/v13_x3/last.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}

EXTRA15 = {                       # Việc 15: đối chứng cho Việc 14 (trộn / bỏ 192 ảnh cùng nguồn val), cùng ảnh edgeai_v14
    "weights/v13_x3_last.keras": "runs/v13_x3/last.keras",
    "ref/split_v7_s4_p3.json": "runs/v7_s4_p3/split.json",
}


EXTRA16 = {                       # Việc 16: pretrain tổng quát COCO + Open Images, nối tiếp v14_real (model đang trên board)
    "weights/v14_real_last.keras": "runs/v14_real/last.keras",
}
# Việc 16: dữ liệu kèm theo (COCO + Open Images đã gộp 8/2, ảnh thực Roboflow, ảnh OV7670 phần train)
EXT16 = ("external/general7", "external/edgeai_v14", "external/ov7670/train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viec", type=int, default=5, choices=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
    a = ap.parse_args()
    OUT = ROOT / "kaggle_upload" / f"edgeai_viec{a.viec}.zip"
    extra = EXTRA if a.viec == 5 else EXTRA9 if a.viec == 9 else EXTRA10 if a.viec == 10 else EXTRA16 if a.viec == 16 else EXTRA15 if a.viec == 15 else EXTRA14 if a.viec == 14 else EXTRA13 if a.viec == 13 else EXTRA11 if a.viec in (11, 12) else {k: v for k, v in EXTRA.items() if not k.endswith(".keras")}
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    if git("diff", "--quiet", "HEAD", "--", "pipeline").returncode:
        commit += "+dirty"
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "pipeline").rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and f.name != "GIT_COMMIT":
                z.write(f, f.relative_to(ROOT).as_posix()); n += 1
        z.writestr("pipeline/GIT_COMMIT", commit + "\n")
        if a.viec in (12, 13, 14, 15):
            ext = sorted((ROOT / ("external/edgeai_v14" if a.viec in (14, 15) else "external/edgeai_v2_btc")).rglob("*.*"))
            assert len(ext) == 2 * 1484, f"{len(ext)} file, cần 2968: chạy pipeline/tools/convert_roboflow.py trước"
            for f in ext:
                z.write(f, f.relative_to(ROOT).as_posix())
        if a.viec == 16:
            for d in EXT16:
                fs = [f for f in sorted((ROOT / d).rglob("*")) if f.is_file()]
                assert fs, f"thiếu {d}: chạy build_coco_oi.py + merge_split.py trước"
                for f in fs:                                  # ảnh JPEG vốn đã nén -> lưu nguyên cho nhanh
                    z.write(f, f.relative_to(ROOT).as_posix(),
                            zipfile.ZIP_STORED if f.suffix == ".jpg" else zipfile.ZIP_DEFLATED)
                print(f"  {d}: {len(fs)} file")
        for dst, src in extra.items():
            assert (ROOT / src).exists(), f"thiếu {src}"
            # file .keras vốn đã là zip -> lưu nguyên, không nén lại
            z.write(ROOT / src, dst, zipfile.ZIP_STORED if dst.endswith(".keras") else zipfile.ZIP_DEFLATED)
    print(f"Đã tạo {OUT}  ({OUT.stat().st_size / 2**20:.1f} MB): {n} file code (commit {commit}) + {len(extra)} file kèm")
    with zipfile.ZipFile(OUT) as z:
        for i in z.infolist():
            if not i.filename.startswith(("pipeline/", "external/")) or i.filename.endswith("GIT_COMMIT"):
                print(f"  {i.file_size / 1024:>9.0f} KB  {i.filename}")


if __name__ == "__main__":
    main()
