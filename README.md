# Robot phân loại rác 3 nhóm – ESP32-S3 + 2 camera + YOLOv8 + Logic mờ

Chạy: `pip install -r requirements.txt` → `python taiche.py` → mở http://localhost:5000

**Database (PostgreSQL, quản lý bằng pgAdmin 4):** trong pgAdmin tạo database `taiche`, rồi sửa mật khẩu trong file `.env` (dòng `DATABASE_URL=...`, app tự đọc khi chạy). App tự tạo bảng từ `schema.sql` (hoặc dán file đó vào Query Tool của pgAdmin).

**Đăng nhập:** lần chạy đầu tạo tài khoản `admin`, mật khẩu in một lần ở console. `admin` điều khiển được mọi thứ; `viewer` chỉ xem (GET). Thêm người dùng: `POST /api/users` `{username, password≥8, role}`. Lịch sử: `GET /api/events`, thống kê: `GET /api/stats-db`, báo cáo CSV: `/api/events.csv`, giao diện: `/dashboard`.

## 3 nhóm rác

| Nhóm                                          | Mã trong code   | Thùng                              |
| --------------------------------------------- | --------------- | ---------------------------------- |
| ☣️ Nguy hại (pin, bóng đèn, hóa chất, thuốc…) | `nguy_hai`      | kịch bản thả `place_nguy_hai`      |
| ♻️ Tái chế (nhựa, giấy, kim loại, thủy tinh…) | `tai_che`       | kịch bản thả `place_tai_che`       |
| 🗑️ Không tái chế (thức ăn, rác lẫn, đồ lỗi…)  | `khong_tai_che` | kịch bản thả `place_khong_tai_che` |

Model YOLO có thể có **lớp chi tiết** (ví dụ `pin`, `chai_nhua`, `thuc_an`) hoặc đúng 3 lớp `nguy_hai`, `tai_che`, `khong_tai_che`.
Mỗi lớp được tự xếp vào một nhóm theo tên (`guess_category()` trong `taiche.py`). Nếu xếp sai, chỉnh trong thẻ **“🗂️ 3 nhóm rác”** trên web; lựa chọn được lưu vào `data/config.json` (`class_map`).

Model `taiche.pt` hiện tại có 3 lớp: `chai` (→ Tái chế), `pin` (→ Nguy hại), `loi` (→ Không tái chế). Gán sẵn trong `data/config.json` (`class_map`), chỉnh được trên web.

## 2 camera

- **Camera 1 (chính)**: nhìn vùng gắp. Có ROI chia 7 vùng gắp (vùng 1–7); vị trí vật (vùng + độ lệch `e`) chỉ lấy từ camera này. Bắt buộc phải bật.
- **Camera 2 (phụ)**: nhìn vật từ góc khác, chỉ **bỏ phiếu thêm** cho nhóm rác. Có ROI riêng. Chọn “— Tắt —” nếu không dùng.

Khi có vật: lấy 5 frame từ mỗi camera. Camera 1 phải thấy vật ≥ 3/5 frame. Nhóm rác là nhóm được nhiều phiếu nhất trên tổng số frame của cả 2 camera và phải đạt tỉ lệ “2 cam thống nhất” (mặc định 60%, chỉnh trên web). `conf` đưa vào logic mờ là trung bình độ tin cậy của các frame thuộc nhóm thắng.

Mẹo: cắm 2 camera vào **2 cổng USB khác nhau** (tốt nhất khác cụm cổng) để đủ băng thông; code đã ép định dạng MJPG để giảm tải.

## Luật mờ nằm ở đâu?

Toàn bộ nằm trong **`taiche.py`**, mục **`LOGIC MO (FUZZY, MAMDANI)`** (tìm chữ `LUAT MO CUA DU AN`):

| Thành phần                                            | Tên trong code                            |
| ----------------------------------------------------- | ----------------------------------------- |
| Hàm thuộc tam giác / hình thang                       | `_tri()`, `_trap()`                       |
| Tập mờ đầu vào `conf` (THẤP/VỪA/CAO)                  | `CONF_LOW_*`, `CONF_MED_*`, `CONF_HIGH_*` |
| Tập mờ đầu vào `e` (NHỎ/VỪA/LỚN)                      | `E_SMALL_*`, `E_MED_*`, `E_LARGE_*`       |
| Tập mờ đầu ra `R` (REJECT/VERIFY/PICK)                | `R_REJECT_*`, `R_VERIFY_*`, `R_PICK_*`    |
| **Suy luận: mờ hóa → 9 luật → hợp kết quả → giải mờ** | `fuzzy_pick_score()`                      |
| Chỗ gọi và dùng kết quả để gắp / xem lại / bỏ         | `handle_detect()`                         |
| Tính `e` (độ lệch tâm)                                | `zone_of()`                               |
| Ghi log để làm báo cáo                                | `log_fuzzy()` → bảng `events` trong PostgreSQL      |

Trên web có thẻ **“🧠 Logic mờ”**: hiện conf, e, điểm R, hành động, mức thuộc từng tập mờ và các luật đang kích hoạt. Dùng để minh họa khi báo cáo.

## Ý nghĩa

**Bài toán:** có nên gắp vật này không? Thay vì một ngưỡng cứng (conf ≥ 0,5 thì gắp, ngược lại thì không), logic mờ cho quyết định chuyển dần theo từng mức, giống cách người suy nghĩ.

**Hai đầu vào**

- `conf` – độ tin cậy trung bình của YOLO (gộp 2 camera) cho nhóm rác thắng phiếu (0..1).
- `e` – độ lệch tâm của vật so với **tâm dải vùng gắp** trên camera 1 (0 = đúng tâm, 1 = sát biên dải).

**Đầu ra** – điểm sẵn sàng gắp `R` (0..100), rồi đổi thành hành động:

| R       | Hành động  | Ý nghĩa                                                |
| ------- | ---------- | ------------------------------------------------------ |
| ≥ 70    | **PICK**   | gửi `RUNHOLD` cho robot gắp                            |
| 40 – 70 | **VERIFY** | chưa chắc → giữ băng tải, nhận diện lại (tối đa 2 lần) |
| < 40    | **REJECT** | không gắp; giữ băng tải chờ bấm “Bỏ qua”               |

Hai ngưỡng 70 và 40 chỉnh được trên web. Các tham số hình dạng tập mờ là hằng số trong code.

**9 luật (AND = min)**

|           | e NHỎ    | e VỪA  | e LỚN                                      |
| --------- | -------- | ------ | ------------------------------------------ |
| conf THẤP | REJECT   | REJECT | REJECT                                     |
| conf VỪA  | VERIFY   | VERIFY | REJECT                                     |
| conf CAO  | **PICK** | VERIFY | **PICK** _(dải gắp rộng nên vẫn gắp được)_ |

**4 bước Mamdani**

1. **Mờ hóa:** đổi `conf`, `e` thành mức thuộc (0..1) vào từng tập mờ.
2. **Áp luật:** mỗi luật lấy `min` của hai điều kiện làm mức kích hoạt.
3. **Hợp kết quả:** mỗi tập đầu ra bị “cắt” ở mức kích hoạt, rồi lấy `max` các tập.
4. **Giải mờ:** lấy trọng tâm (centroid) trên 101 điểm R = 0..100 để ra một con số.

**Cổng an toàn (ngoài logic mờ):** nếu `conf` < “ngưỡng tin cậy tối thiểu” trên web hoặc `e` > 0,95 thì REJECT luôn.

## Lưu ý khi chỉnh

- Mốc `CONF_*` đã trả về giá trị gốc (THẤP < 0,25–0,45 · VỪA đỉnh 0,50 · CAO ≥ 0,55–0,75) vì model mới (mAP50 ≈ 0,89) cho confidence cao. Ngưỡng tin cậy tối thiểu mặc định 0,25.
- Mỗi lần suy luận được ghi vào bảng `events` trong PostgreSQL (thời gian, nhóm rác, lớp model, vùng, conf, e, R, action) để vẽ đồ thị hoặc chép vào báo cáo. Nếu có file cũ (định dạng 7 cột), hãy đổi tên/xóa để file mới có tiêu đề đúng.

## Cấu trúc

```
taiche.py          server (UART + 2 camera + YOLO + 3 nhóm rác + logic mờ + quy trình 2 pha)
templates/taiche.html   giao diện web
train_taiche_colab.ipynb  huấn luyện YOLOv8 trên Google Colab → taiche.pt
firmware/          firmware ESP32-S3 (giữ nguyên sơ đồ chân)
data/              kịch bản, cấu hình, home, fuzzy_log.csv
```

Sơ đồ chân ESP32-S3: PCA9685 SDA=8, SCL=9 · BTS7960 RPWM=2, LPWM=4 · Encoder A=5, B=6 · Cảm biến LM393=19 · UART 115200 qua USB.

## Đổi kênh servo trên web (không cần sửa Arduino)

Cả **6 servo** (Base, Shoulder, Elbow, Wrist, Tool Rotate, Gripper) đều đi qua PCA9685. Dây servo cắm vào **kênh CH0–CH15 bất kỳ**;
thẻ **“🔌 Kênh PCA9685 của từng servo”** trên web cho chọn kênh cho từng servo (2 servo không được trùng kênh), nút **Thử** làm servo nhúc nhích để kiểm tra.
Bảng kênh được lưu trong `data/config.json` (`pca_map`) và server tự gửi `SETMAP` xuống ESP32 mỗi khi kết nối hoặc khi board khởi động lại (READY). Mặc định CH0–CH5.
Chân SDA/SCL của PCA9685 và các chân băng tải/cảm biến vẫn nằm trong firmware (`firmware/robot_teaching_web.ino`).
