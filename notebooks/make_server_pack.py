"""Đóng gói mọi thứ để train Việc 16 trên server GPU -> kaggle_upload/edgeai_v16_server.zip.

Giữ nguyên cấu trúc thư mục dự án, giải nén ở server là chạy notebooks/train_viec16_server.ipynb được ngay:
  pipeline/ (code), classes.txt, notebooks/train_viec16_server.ipynb
  train/{images,labels}            ảnh render BTC (chỉ đọc, dùng cho phần 30% loss)
  external/general7                COCO + Open Images 7 lớp, chia 8/2
  external/edgeai_v14              ảnh thực Roboflow
  external/ov7670/train            ảnh OV7670 đã gán nhãn
  runs/v14_real/{last.keras,class_thresh.json}   model khởi tạo
Chỉ đọc file dự án, không sửa gì.  python notebooks/make_server_pack.py
"""
import subprocess, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = ["pipeline", "train", "external/general7", "external/edgeai_v14", "external/ov7670/train"]
FILES = ["classes.txt", "notebooks/train_viec16_server.ipynb", "runs/v14_real/last.keras",
         "runs/v14_real/class_thresh.json"]


def main():
    out = ROOT / "kaggle_upload" / "edgeai_v16_server.zip"
    out.parent.mkdir(exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    commit = git("rev-parse", "--short", "HEAD").stdout.strip() + ("+dirty" if git("diff", "--quiet", "HEAD", "--", "pipeline").returncode else "")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in DIRS:
            fs = [f for f in sorted((ROOT / d).rglob("*")) if f.is_file() and "__pycache__" not in f.parts]
            assert fs, f"thiếu {d}"
            for f in fs:                                           # ảnh đã nén sẵn -> lưu nguyên cho nhanh
                z.write(f, f.relative_to(ROOT).as_posix(),
                        zipfile.ZIP_STORED if f.suffix in (".jpg", ".png", ".keras") else zipfile.ZIP_DEFLATED)
            print(f"  {d}: {len(fs)} file")
        for f in FILES:
            assert (ROOT / f).exists(), f"thiếu {f}"
            z.write(ROOT / f, f, zipfile.ZIP_STORED if f.endswith(".keras") else zipfile.ZIP_DEFLATED)
        z.writestr("pipeline/GIT_COMMIT", commit + "\n")
    print(f"Đã tạo {out} ({out.stat().st_size / 2**20:.0f} MB), commit {commit}")


if __name__ == "__main__":
    main()
