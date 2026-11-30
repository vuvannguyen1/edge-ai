"""Studio vòng lặp: chụp bằng OV7670 -> board detect -> sửa box/nhãn -> lưu -> train trên máy -> đẩy trọng số lên board.

Chạy (từ thư mục EdgeAI), rồi mở http://127.0.0.1:8765 :
  .venv-torch/Scripts/python.exe pipeline/loop/studio.py --board http://<IP board>

Board và máy tính phải cùng mạng WiFi (firmware chế độ STA). Ảnh + nhãn YOLO lưu ở du_lieu_ngoai/ov7670/{train,valid}.
Valid chọn THEO VẬT: ảnh valid chỉ chứa những vật giữ riêng (không chụp cho train) để đo khả năng nhận vật lạ;
tên vật ghi kèm ở du_lieu_ngoai/ov7670/meta.jsonl, studio cảnh báo khi một vật có ở cả hai phần.
Train = pipeline/loop/train_round.py (tiến trình nền).
"""
import argparse, json, re, subprocess, sys, threading, time, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train_round as tr                                       # noqa: E402
from model_pkg import deploy                                   # noqa: E402

OV = tr.OV
PENDING = tr.LOOP / "pending"                                  # ảnh vừa chụp, chưa lưu nhãn
S = {"board": "", "train_proc": None, "train_dir": None}
LOCK = threading.Lock()


def board_get(path, timeout=30):
    with urllib.request.urlopen(S["board"].rstrip("/") + path, timeout=timeout) as r:
        return r.read()


def board_post(path, data=b"", timeout=45):
    req = urllib.request.Request(S["board"].rstrip("/") + path, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def retry(fn, tries=3, what=""):
    """WiFi yếu: kết nối đứt giữa chừng (IncompleteRead), hết thời gian chờ... -> thử lại, chờ tăng dần."""
    for k in range(tries):
        try:
            return fn()
        except Exception as e:                                 # noqa: BLE001
            if k == tries - 1:
                raise RuntimeError(f"{what}: {type(e).__name__} sau {tries} lần thử ({e})") from e
            time.sleep(1.5 * (k + 1))


def capture():
    """Board chụp (/snap, giữ ảnh) -> board detect trên đúng ảnh đó (/run?src=snap, không câu hỏi)."""
    PENDING.mkdir(parents=True, exist_ok=True)

    def snap():
        jpg = board_get("/snap?" + str(time.time()))
        assert jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9", "ảnh JPEG không trọn vẹn"
        return jpg
    jpg = retry(snap, what="tải ảnh chụp")
    t0 = time.time()
    res = json.loads(retry(lambda: board_post("/run?src=snap", b""), what="detect trên board"))
    rid = time.strftime("ov_%Y%m%d_%H%M%S")
    (PENDING / f"{rid}.jpg").write_bytes(jpg)
    return {"id": rid, "dets": res.get("dets", []), "ms_det": res.get("ms_det"), "ms_round": round((time.time() - t0) * 1000)}


def n_saved():
    return {sp: len(list((OV / sp / "images").glob("*.jpg"))) for sp in ("train", "valid")}


META = OV / "meta.jsonl"                                       # mỗi dòng: {id, split, tag, n_box, t}


def read_meta():
    out = {}
    if META.exists():
        for line in META.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line); out[m["id"]] = m
    return out


def tag_sets():
    """Tên vật đã ghi ở train / valid; vật có ở cả hai -> valid không còn đo được vật lạ."""
    tags = {"train": set(), "valid": set()}
    for m in read_meta().values():
        if (OV / m["split"] / "images" / f"{m['id']}.jpg").exists():
            tags[m["split"]].update(t.strip() for t in m.get("tag", "").split(",") if t.strip())
    return {"tags_valid": sorted(tags["valid"]), "tags_both": sorted(tags["train"] & tags["valid"])}


def save(rid, boxes, split, tag=""):
    """boxes: [{c:int, x1,y1,x2,y2: 0..1}] -> YOLO 'cls cx cy w h' (chuẩn hóa).
    split: train | valid (ảnh chỉ chứa vật giữ riêng) | auto (cứ 5 ảnh 1 ảnh valid, kiểu cũ)."""
    src = PENDING / f"{rid}.jpg"
    assert re.fullmatch(r"ov_\d{8}_\d{6}", rid) and src.exists(), "ảnh không tồn tại"
    assert split in ("train", "valid", "auto"), "split sai"
    tag = ",".join(t for t in (re.sub(r"\s+", "_", p.strip().lower()) for p in tag.split(",")) if t)[:120]
    if split == "auto":
        total = sum(n_saved().values())
        split = "valid" if total % 5 == 4 else "train"         # 1/5 ảnh làm valid
    for sub in ("images", "labels"):
        (OV / split / sub).mkdir(parents=True, exist_ok=True)
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = (max(0.0, min(1.0, float(b[k]))) for k in ("x1", "y1", "x2", "y2"))
        x1, x2 = min(x1, x2), max(x1, x2); y1, y2 = min(y1, y2), max(y1, y2)
        if (x2 - x1) * 320 < 3 or (y2 - y1) * 240 < 3:
            continue
        c = int(b["c"]); assert 0 <= c < 7
        lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    src.replace(OV / split / "images" / src.name)
    (OV / split / "labels" / f"{rid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    with open(META, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": rid, "split": split, "tag": tag, "n_box": len(lines),
                            "t": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
    return {"split": split, "n_box": len(lines), **{"saved": n_saved()}}


def start_train(epochs, btc_weight=0.3):
    with LOCK:
        p = S["train_proc"]
        if p and p.poll() is None:
            raise RuntimeError("đang train")
        before = set(tr.LOOP.glob("r[0-9]*"))
        S["train_proc"] = subprocess.Popen([sys.executable, str(HERE / "train_round.py"), "--epochs", str(epochs),
                                            "--btc-weight", str(btc_weight)],
                                           cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):                                    # chờ thư mục vòng mới xuất hiện
            new = set(tr.LOOP.glob("r[0-9]*")) - before
            if new:
                S["train_dir"] = max(new); break
            time.sleep(0.1)


_CRC = {}


def crc_of(run_dir):
    """crc32 của det_int8.tflite (= crc board báo ở GET /model), nhớ theo mtime."""
    import zlib
    f = Path(run_dir) / "det_int8.tflite"
    if not f.exists():
        return None
    key = (str(f), f.stat().st_mtime)
    if key not in _CRC:
        _CRC[key] = f"{zlib.crc32(f.read_bytes()) & 0xFFFFFFFF:08x}"
    return _CRC[key]


def run_dir_of(name):
    """'v14' = model gốc (runs/v14_real), 'rNN' = vòng lặp, 'v16_ft'... = run ngoài vòng lặp (runs/<tên>)."""
    if name == "v14":
        return tr.BASE_RUN
    if re.fullmatch(r"v\d+_[a-z0-9_]+", name):
        return ROOT / "runs" / name
    assert re.fullmatch(r"r\d+", name), "tên vòng sai"
    return tr.LOOP / name


def bases():
    """Model nền deploy được: v14 gốc + các run v16 trở đi đã export INT8 (runs/v1[6-9]*/det_int8.tflite)."""
    out = [{"name": "v14", "label": "v14 (gốc)", "crc": crc_of(tr.BASE_RUN)}]
    for d in sorted((ROOT / "runs").glob("v[1-9][0-9]_*")):
        if int(re.match(r"v(\d+)", d.name)[1]) >= 16 and (d / "det_int8.tflite").exists() and (d / "summary.json").exists():
            out.append({"name": d.name, "label": d.name, "crc": crc_of(d)})
    return out


def rounds():
    out = []
    for d in sorted(tr.LOOP.glob("r[0-9]*")):
        j = d / "round.json"
        info = json.loads(j.read_text(encoding="utf-8")) if j.exists() else {"running": True}
        out.append({"name": d.name, "crc": crc_of(d) if info.get("ok") else None, **info})
    return out


def status():
    p, d = S["train_proc"], S["train_dir"]
    log = ""
    if d and (Path(d) / "round.log").exists():
        txt = (Path(d) / "round.log").read_text(encoding="utf-8", errors="replace").splitlines()
        steps = [l for l in txt if l.startswith(("[", "      ", "LỖI", "XONG"))]
        tail = [l for l in txt if re.match(r"^\s*(Epoch|\d+/\d+|mAP|.*map50)", l)][-3:]
        log = "\n".join(steps + tail)
    return {"board": S["board"], "saved": n_saved(), "training": bool(p and p.poll() is None),
            "train_log": log, "rounds": rounds(), "current": tr.state()["current"],
            "bases": bases(), **tag_sets()}


def do_deploy(name):
    d = run_dir_of(name)
    assert (d / "det_int8.tflite").exists(), "vòng chưa có model"
    try:
        res = deploy(S["board"], d)
    except Exception as e:                                     # noqa: BLE001 - WiFi chậm: board có thể đã nạp xong
        crc = crc_of(d)
        info = json.loads(board_get("/model", timeout=30))
        res = {"ok": info.get("crc") == crc, "msg": f"hết thời gian chờ ({e}); crc board {info.get('crc')} / {crc}",
               "model": info}
    if res.get("ok"):
        st = tr.state(); st["current"] = str(d.relative_to(ROOT)); st["deployed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tr.save_state(st)
    return res


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", len(b))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        try:
            if self.path == "/":
                return self._send(200, (HERE / "studio.html").read_bytes(), "text/html; charset=utf-8")
            if self.path.startswith("/api/status"):
                return self._send(200, status())
            m = re.fullmatch(r"/img/(ov_\d{8}_\d{6})\.jpg", self.path.split("?")[0])
            if m:
                for p in [PENDING / f"{m[1]}.jpg", *(OV / sp / "images" / f"{m[1]}.jpg" for sp in ("train", "valid"))]:
                    if p.exists():
                        return self._send(200, p.read_bytes(), "image/jpeg")
            if self.path.startswith("/api/board_model"):
                return self._send(200, board_get("/model"), "application/json")
            self._send(404, {"error": "không có"})
        except Exception as e:                                 # noqa: BLE001
            self._send(500, {"error": str(e)})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/board":
                S["board"] = body["board"].strip(); return self._send(200, {"board": S["board"]})
            if self.path == "/api/capture":
                return self._send(200, capture())
            if self.path == "/api/save":
                return self._send(200, save(body["id"], body["boxes"], body.get("split", "train"), body.get("tag", "")))
            if self.path == "/api/train":
                start_train(int(body.get("epochs", 20)), float(body.get("btc_weight", 0.3))); return self._send(200, {"started": True})
            if self.path == "/api/deploy":
                return self._send(200, do_deploy(body["round"]))
            self._send(404, {"error": "không có"})
        except Exception as e:                                 # noqa: BLE001
            self._send(500, {"error": str(e)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="", help="ví dụ http://192.168.1.50 (đổi được trên giao diện)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    S["board"] = a.board
    print(f"Studio: http://127.0.0.1:{a.port}  (board: {a.board or 'chưa đặt'})")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
