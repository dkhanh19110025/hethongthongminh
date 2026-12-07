"""
Tu dong chup anh de gan nhan: moi 1 giay chup 1 anh tu camera USB ben ngoai (khong dung cam laptop).

Vi du:
    python chup_anh.py --list                 liet ke camera
    python chup_anh.py --ten quyt             chup anh quyt vao thu muc anh/quyt ngay canh file nay (tu chon camera USB ngoai)
    python chup_anh.py --ten tao --cam 2      chon dung camera so 2
    python chup_anh.py --ten chanh --gian-cach 0.5 --khong-xem

Phim: q hoac Esc = dung, p = tam dung / tiep tuc.  (Dong cua so xem truoc bang --khong-xem thi dung Ctrl+C.)
Luu y: tat server traicay.py truoc khi chay, vi 2 chuong trinh khong dung chung 1 camera duoc.
"""
import argparse
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))     # anh luon luu canh file nay, chay tu thu muc nao cung duoc
BACKENDS = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
LAPTOP_CAM = 0          # camera 0 thuong la camera tich hop cua laptop -> khong tu chon, tru khi ban ghi ro --cam 0


def open_camera(idx):
    """Mo camera idx (thu lan luot cac backend cua Windows). Tra ve VideoCapture hoac None."""
    for backend in BACKENDS:
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)       # cung do phan giai voi server nhan dien
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if any(cap.read()[0] for _ in range(10)):    # camera moi mo thuong tra vai khung den dau tien
            return cap
        cap.release()
    return None


def scan(first=0, max_index=6):
    """Cac camera mo duoc: [(index, rong, cao)]."""
    found = []
    for i in range(first, max_index):
        cap = open_camera(i)
        if cap is not None:
            found.append((i, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
            cap.release()
    return found


def main():
    ap = argparse.ArgumentParser(description="Tu dong chup anh moi 1 giay tu camera USB ngoai")
    ap.add_argument("--list", action="store_true", help="liet ke camera roi thoat")
    ap.add_argument("--cam", type=int, help="chi so camera (mac dinh: camera USB ngoai dau tien, bo qua cam laptop so 0)")
    ap.add_argument("--ten", default="anh", help="ten nhom/lop, dung lam ten thu muc va tien to file (vd quyt, tao, chanh, khong_phai_qua)")
    ap.add_argument("--thu-muc", default=os.path.join(HERE, "anh"), help="thu muc goc de luu (mac dinh: thu muc 'anh' canh file nay)")
    ap.add_argument("--gian-cach", type=float, default=1.0, help="so giay giua 2 lan chup (mac dinh 1)")
    ap.add_argument("--so-anh", type=int, default=0, help="dung sau N anh (0 = chup mai den khi bam q)")
    ap.add_argument("--khong-xem", action="store_true", help="khong hien cua so xem truoc")
    a = ap.parse_args()
    if a.gian_cach <= 0:
        sys.exit("--gian-cach phai > 0")

    if a.list:
        cams = scan()
        print("Camera mo duoc:" if cams else "Khong thay camera nao.")
        for i, w, h in cams:
            print(f"  camera {i}: {w}x{h}" + ("  (thuong la cam laptop)" if i == LAPTOP_CAM else ""))
        return

    if a.cam is not None:
        idx = a.cam
    else:
        ext = scan(first=LAPTOP_CAM + 1)             # khong mo camera laptop (so 0) khi do tim
        if not ext:
            sys.exit("Khong thay camera USB ngoai (chi co cam laptop hoac khong co gi). "
                     "Cam USB vao roi chay lai, hoac dung --list / --cam N.")
        idx = ext[0][0]
    cap = open_camera(idx)
    if cap is None:
        sys.exit(f"Khong mo duoc camera {idx}. Kiem tra cap USB, hoac tat chuong trinh khac dang dung camera (vd server traicay.py).")

    out = os.path.join(a.thu_muc, a.ten)
    os.makedirs(out, exist_ok=True)
    print(f"Camera {idx} -> {out}  (moi {a.gian_cach:g} giay 1 anh). Bam q/Esc de dung, p de tam dung.")

    n, paused, next_shot, fails = 0, False, time.monotonic(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fails += 1
                if fails > 100:
                    sys.exit("Mat tin hieu camera (rut cap?). Da dung.")
                time.sleep(0.03)
                continue
            fails = 0
            now = time.monotonic()
            if not paused and now >= next_shot:
                next_shot = max(next_shot + a.gian_cach, now)     # giu nhip deu, khong don anh khi may cham
                n += 1
                name = f"{a.ten}_{time.strftime('%Y%m%d_%H%M%S')}_{n:04d}.jpg"
                cv2.imwrite(os.path.join(out, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(f"[{n}] {name}")
                if a.so_anh and n >= a.so_anh:
                    break
            if a.khong_xem:
                time.sleep(0.01)
                continue
            view = frame.copy()
            cv2.putText(view, f"{a.ten}  anh: {n}" + ("  [TAM DUNG]" if paused else ""), (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255) if paused else (80, 220, 120), 2)
            cv2.imshow("Chup anh (q = dung, p = tam dung)", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("p"):
                paused = not paused
                next_shot = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"Xong: {n} anh trong {out}")


if __name__ == "__main__":
    main()
