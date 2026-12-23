# Robot phân loại trái cây (táo, chanh, không phải quả) – ESP32-S3 + 2 camera + YOLOv8 + Logic mờ

Chạy: `pip install -r requirements.txt` → `python traicay.py` → mở http://localhost:5000

**Database (PostgreSQL, quản lý bằng pgAdmin 4):** trong pgAdmin tạo database `phanloai`, rồi sửa mật khẩu trong file `.env` (dòng `DATABASE_URL=...`, app tự đọc khi chạy). App tự tạo bảng từ `schema.sql` (hoặc dán file đó vào Query Tool của pgAdmin).

**Đăng nhập:** 2 tài khoản cố định (tạo lại mỗi lần khởi động, khai báo ở `FIXED_USERS` trong `db.py`): `nhom6` (Người dùng, vào `/`: trang điều khiển với 2 camera và kịch bản gắp/thả) và `duykhanh` (Admin, vào `/admin` sau khi nhập mã 6 số gửi về email `ADMIN_EMAIL` trong `.env`). Trang `/admin` có: dashboard, quản lý danh mục, thiết bị, lịch sử, báo cáo (CSV / in PDF); admin vẫn mở được `/` để điều khiển.

## 3 nhóm

| Nhóm | Mã trong code | Thùng / kịch bản thả |
| --- | --- | --- |
| 🍎 Táo | `tao` | `place_tao` |
| 🍋 Chanh | `chanh` | `place_chanh` |
| 🚮 Không phải quả | `khong_phai_qua` | `place_khong_phai_qua` (gắp bỏ vật lạ) |

Máy tính chạy YOLO, chọn vùng gắp từ `zone1_pick` đến `zone7_pick` và chọn kịch bản thả `place_*` theo nhóm. ESP32-S3 điều khiển tay máy và băng tải. Với `merge_phases: true`, máy tính gộp hai pha thành một lệnh `RUN` nếu đủ bộ đệm. Nếu tách pha, máy tính gửi `RUNHOLD`, đợi `DONE` rồi gửi `RUN` để thả.

Model YOLO nên có 3 lớp `tao`, `chanh`, `khong_phai_qua` (huấn luyện bằng `train_phanloai_colab.ipynb`). Lớp tự xếp nhóm theo tên (`guess_category()`), chỉnh được trên web.

## Camera USB

Trên Windows, web lấy tên thiết bị qua `cv2-enumerate-cameras` và chỉ cho phép các mã USB trong `data/config.json` → `usb_cameras`. Số 2 gắn với `4a54:5233` (Web Camera), số 0 gắn với `046d:0836` (B525). Webcam tích hợp của laptop đã được loại khỏi danh sách. Quét camera chỉ đọc danh sách thiết bị. Khi camera được chọn mất kết nối, chương trình chờ đúng thiết bị đó.

- **Camera 1 (chính)**: nhìn vùng gắp. Có ROI chia 7 vùng gắp (vùng 1–7); vị trí vật (vùng + độ lệch `e`) chỉ lấy từ camera này. Bắt buộc phải bật.
- **Camera 2 (phụ)** nhìn vật từ góc khác và bỏ phiếu thêm cho nhóm trái cây. Có ROI riêng. Chọn “— Tắt —” nếu không dùng.

### Căn tâm 7 vùng gắp

1. Tạm dừng tay máy và dừng băng tải. Trong **Cấu hình ROI & PCA9685 → ROI Camera 1**, chỉnh X, Y, Rộng và Cao để cả bảy tâm nằm trên mặt băng tải. Mỗi tâm phải trùng vị trí đã dạy cho kịch bản gắp tương ứng.
2. Chỉnh **Bán kính tự gắp quanh tâm Cam 1** từ 10% đến 150%. Mức 100% là vòng lớn nhất nằm gọn trong một hàng. Mặc định `center_radius_pct` là 125% để nhận cả vật lệch sang hai bên. Phần vòng mở rộng vẫn nằm trong ROI, mỗi vật chỉ tính vào hàng có tâm gần nhất. Bảy tâm và cách tính độ lệch cho logic mờ giữ nguyên. Kiểm tra tầm gắp thực tế khi tăng bán kính.
3. Bật **Khung trực tiếp**. Chấm trắng là tâm khung YOLO của từng sản phẩm. Vòng vàng chuyển xanh khi chấm trắng nằm trong vòng. Bảng **Nhận diện trực tiếp** hiện sản phẩm theo từng camera, kể cả lúc lệch tâm. Cam 2 chỉ hỗ trợ phân loại.
4. Bấm **Thử nhận diện** để xem số khung hình đạt điều kiện, vùng và độ lệch tâm. Nút thử không gửi lệnh gắp. Nếu nạp model lỗi, nút này sẽ thử nạp lại `phanloai.pt`.

Khi cảm biến thấy vật, ESP32 dừng băng tải và gửi `DETECT`. Sau thời gian chờ vật đứng yên, Cam 1 theo dõi vật tối đa 45 giây. Ở chế độ **gắp trực tiếp** (tắt logic mờ), máy có thể gửi lệnh ngay khi Cam 1 xác nhận cùng loại trong cùng một vòng ở 3 khung hình, các phiếu đã nhận đều cùng loại và đạt ngưỡng tin cậy. Nếu các phiếu khác nhau, máy lấy tối đa 5 khung hình mỗi camera để xét tiếp. Cam 2 chỉ hỗ trợ phân loại. Mức tin cậy thấp nhất là 10%, bằng ngưỡng lọc của YOLO. Các ngưỡng PICK và VERIFY chỉ điều khiển tay máy khi bật logic mờ.

Trong trạng thái **ĐANG THEO DÕI**, tay máy có thể chạy ngay khi đủ điều kiện. Tạm dừng trước khi chỉnh vật hoặc dạy kịch bản. Nút **Thử nhận diện** vẫn lấy tối đa 5 khung hình mỗi camera và không gửi lệnh chuyển động.

### Khi băng chuyền đang giữ vật

- Nếu tay máy tạm dừng, nhận diện chưa đạt hoặc thiếu kịch bản, băng chuyền tiếp tục dừng. Hệ thống không tự bỏ qua vật khi hết thời gian chờ.
- Trước khi gắp, chương trình kiểm tra cả kịch bản gắp đúng vùng và kịch bản thả đúng nhóm. Hai pha phải có bước hợp lệ và góc kẹp (servo 5, CH4 theo bảng mặc định) phải có thay đổi. Phần mềm không thể xác nhận vật đã được gắp và thả thành công bằng góc servo.
- Khi cảm biến đang giữ vật và tay máy tạm dừng, **Bật tự động và gắp khi gần tâm** khởi động lại việc theo dõi. Nếu đã bật tự động nhưng hết thời gian hoặc thiếu kịch bản, kiểm tra lại và bấm **Nhận diện lại và gắp**. Lưu kịch bản không kích hoạt chuyển động.
- ESP32 tự chạy lại băng chuyền sau khi hoàn tất cả hai pha nếu chưa có lệnh dừng. **Dừng kịch bản** hủy lượt hiện tại và dừng cả tay máy lẫn băng chuyền.

Các khung hình đạt điều kiện ở vùng đã chọn và phiếu Cam 2 được cộng theo độ tin cậy để chọn nhóm. Nhóm thắng phải đạt tỉ lệ “2 cam thống nhất” và độ tin cậy tối thiểu. `conf` là độ tin cậy trung bình của các phiếu cho nhóm thắng.

Nếu hình bị đứng, xem FPS và trạng thái trên thanh công cụ. Chọn lại **2 — Web Camera** ở Cam 1 và **Tắt** ở Cam 2 rồi bấm **Dùng** để thử mở lại luồng lỗi. Nút **Kết nối** bên cạnh COM dùng riêng cho ESP32.

## Luật mờ nằm ở đâu?

Toàn bộ nằm trong **`traicay.py`**, mục **`LOGIC MO (FUZZY, MAMDANI)`** (tìm chữ `LUAT MO CUA DU AN`):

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
- `e` – khoảng cách hai chiều giữa tâm khung YOLO và tâm vùng trên Cam 1, chia cho nửa cạnh ngắn của vùng và giới hạn ở 1.

**Đầu ra** – điểm sẵn sàng gắp `R` (0..100), rồi đổi thành hành động:

| R       | Hành động  | Ý nghĩa                                                |
| ------- | ---------- | ------------------------------------------------------ |
| ≥ 70    | **PICK**   | gửi `RUNHOLD` cho robot gắp                            |
| 40 – 70 | **VERIFY** | chưa chắc → giữ băng tải, nhận diện lại (tối đa 2 lần) |
| < 40    | **REJECT** | giữ băng tải dừng để kiểm tra lại vật |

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
traicay.py          server (UART + 2 camera + YOLO + 3 nhóm trái cây + logic mờ + quy trình 2 pha)
templates/phanloai.html   giao diện web
train_phanloai_colab.ipynb  huấn luyện YOLOv8 trên Google Colab → phanloai.pt
firmware/          firmware ESP32-S3 (giữ nguyên sơ đồ chân)
data/              kịch bản, cấu hình, home, fuzzy_log.csv
```

## Nạp và kiểm tra ESP32-S3

| Thiết bị | Chân GPIO trên ESP32-S3 | Lưu ý |
| --- | --- | --- |
| PCA9685 | SDA 8, SCL 9 | Địa chỉ `0x40`, 50 Hz, mặc định CH0–CH5 |
| BTS7960 | RPWM 2, LPWM 4 | Kiểm tra cả R_EN và L_EN trên module |
| Encoder | A 5, B 6 | Đếm cạnh lên A, đọc B để xác định chiều |
| LM393 | DO 19 | Mức LOW khi có vật, lọc 80 ms |
| Máy tính | UART0 qua CH343 | 115200 baud, mỗi lệnh kết thúc bằng xuống dòng |

**Dùng cổng USB–UART (CH343)** theo sơ đồ này. GPIO19 và GPIO20 dùng chung với [USB tích hợp của ESP32-S3](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/peripherals/gpio.html). Để dùng USB tích hợp, cần chuyển dây DO sang GPIO trống, sửa `SENSOR_PIN` tương ứng rồi bật USB CDC On Boot.

1. Đỡ tay máy, ngắt nguồn động cơ và servo khi đấu dây, nạp và thử UART. Dùng [mức logic 3,3 V](https://documentation.espressif.com/esp32-s3_datasheet_en.pdf) cho tín hiệu vào ESP32-S3. Đo ngõ ra LM393 và encoder, chuyển mức nếu lên 5 V. Cấp [VCC của PCA9685](https://learn.adafruit.com/16-channel-pwm-servo-driver/pinouts) bằng 3,3 V, dùng nguồn riêng đủ dòng cho V+ của servo và nối chung GND.
2. Mở [robot_teaching_web.ino](firmware/robot_teaching_web/robot_teaching_web.ino) trong Arduino IDE. Cấu hình đã biên dịch thử dùng **ESP32S3 Dev Module**, gói **esp32 by Espressif Systems 3.3.12**, **Adafruit PWM Servo Driver Library 3.0.3** và **Adafruit BusIO 1.17.4**. Đặt **USB CDC On Boot**, **USB DFU On Boot** và **USB Firmware MSC On Boot** thành **Disabled** nếu có. Chọn đúng COM của CH343 và nạp.
3. Trong Serial Monitor chọn 115200 và Newline. Gửi `PING` để kiểm tra `PONG`. Gửi `STATUS` và kiểm tra `belt=STOP`, `pca=OK`, `drive=OK`, `sda=8,scl=9,addr=0x40,i2c=OK`. Che rồi bỏ tay khỏi cảm biến, gửi lại `STATUS` mỗi lần để kiểm tra `sensor=BLOCK` và `sensor=CLEAR`. Trước khi kết nối web, `map=WAIT` là bình thường.
4. Dùng `BELT:STATUS` đọc `count` trước và sau một vòng trục ra, chờ ít nhất 200 ms cho lần cập nhật cuối. Giá trị tuyệt đối của chênh lệch phải bằng `ENC_PPR` (đang giả định 330). Kiểm tra thông số động cơ thực tế trước khi dùng PID.
5. Đóng Serial Monitor để giải phóng COM. Chạy `python traicay.py`, kết nối trên web và kiểm tra log `HOME_SET`, `MAP_SET`, `map=OK`. Khi reset, firmware tắt xung trên cả 16 kênh PCA9685 dành riêng cho tay máy. Lệnh **Về home**, chỉnh servo hoặc chạy kịch bản đầu tiên sẽ cấp xung cho cả sáu khớp. Kiểm tra tư thế HOME và giới hạn cơ khí khi chưa mang tải. Góc trên web là góc phần mềm đã ra lệnh, không có cảm biến phản hồi từng khớp.

**Có PONG nhưng tay máy không chạy.** Nếu thấy `pca=ERROR,map=WAIT`, ESP32 đang khóa lệnh chuyển động. Đối chiếu chân SDA/SCL do firmware báo với dây thực tế trước khi chỉnh kênh servo. Ví dụ, nếu bo báo `sda=10,scl=11` trong khi dây ở GPIO8/9, nạp lại đúng tệp ở bước 2. Nếu chân đã đúng, xem kết quả quét I2C lúc khởi động. `i2c=NONE` nghĩa là không có thiết bị trả lời, còn `i2c=WRITE` báo lỗi ghi xung. Đỡ tay máy và ngắt nguồn trước khi kiểm tra dây, VCC, GND và địa chỉ. Sau khi xử lý, reset bo và kiểm tra lại trên web cho đến khi có cả `pca=OK` và `map=OK`.

**Chạy thử không tải.** Băng tải chờ bấm **Chạy**. Khi có vật, băng tải dừng và gửi `DETECT`. Nút **Dừng kịch bản** gửi `STOP`, hủy chuyển động, giữ xung servo ở góc hiện tại và dừng băng tải. Nút **Dừng** trong mục băng tải chỉ dừng băng tải và hủy tự chạy lại. Khi mất liên lạc 6 giây, băng tải dừng, kịch bản đã nhận trên bo vẫn chạy hết. Nếu PWM từ 50/255 trở lên và không có xung encoder liên tục 1,5 giây, bo dừng băng tải và báo `Belt STALL`. Cần có cách ngắt nguồn truyền động độc lập khi thử máy.

**Trước khi phân loại tự động**, kiểm tra nhãn của `phanloai.pt`, dạy đủ chuỗi gắp cho từng vùng sử dụng và dạy tọa độ thả riêng cho từng thùng. Nếu model chỉ có `tao` và `chanh`, vật không được phát hiện sẽ đi vào trạng thái chờ. Cần model có lớp `khong_phai_qua` để nhận diện trực tiếp nhóm thứ ba.

## Đổi kênh servo trên web (không cần sửa Arduino)

Cả **6 servo** (Base, Shoulder, Elbow, Wrist, Gripper, Tool Rotate) đều đi qua PCA9685. Dây servo cắm vào **kênh CH0–CH15 bất kỳ**;
thẻ **“🔌 Kênh PCA9685 của từng servo”** trên web cho chọn kênh cho từng servo (2 servo không được trùng kênh), nút **Thử** làm servo nhúc nhích để kiểm tra.
Bảng kênh được lưu trong `data/config.json` (`pca_map`) và server tự gửi `SETMAP` xuống ESP32 mỗi khi kết nối hoặc khi board khởi động lại (READY). Mặc định CH0–CH5.
Máy tính cũng gửi lại HOME từ `data/home.json` mỗi khi kết nối hoặc nhận `READY`. Khi đổi dây servo, hãy ngắt nguồn servo trước và kiểm tra lại thứ tự kênh.

