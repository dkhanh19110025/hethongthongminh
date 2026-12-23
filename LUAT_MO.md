# Luật mờ trong dự án (giải thích chi tiết)

Toàn bộ nằm trong `traicay.py`, mục **LOGIC MỜ (FUZZY, MAMDANI)**. Tìm hàm `fuzzy_pick_score()`.

## 1. Bài toán

Sau khi YOLO nhận ra một vật, robot phải quyết định: **gắp, xem lại, hay bỏ qua?**

Cách thông thường là một ngưỡng cứng, ví dụ `conf >= 0,5` thì gắp. Cách này có nhược điểm: `conf = 0,49` bị bỏ còn `0,51` được gắp, chỉ chênh 0,02 mà kết quả khác hẳn.
Logic mờ cho quyết định **chuyển dần** theo từng mức, giống cách người suy nghĩ:

> "Tin cậy cao và vật nằm gần tâm vùng thì gắp. Tin cậy vừa thì xem lại. Tin cậy thấp thì bỏ qua."

## 2. Hai đầu vào

| Biến   | Ý nghĩa                                                                         | Khoảng  |
| ------ | ------------------------------------------------------------------------------- | ------- |
| `conf` | Độ tin cậy trung bình của YOLO qua 5 khung hình                                 | 0 đến 1 |
| `e`    | Độ lệch tâm: vật cách **tâm vùng gắp** bao xa (0 = đúng tâm, 1 = sát biên vùng) | 0 đến 1 |

`zone_of()` tính khoảng cách Euclid từ tâm khung YOLO đến tâm vùng trên Cam 1. Chia khoảng cách này cho nửa cạnh ngắn của vùng và giới hạn ở 1 để có `e`. Khi xét gắp, hệ thống lấy trung vị của `e` từ các khung hình đạt điều kiện trong cùng một vòng.

Sau khi cảm biến dừng băng tải, Cam 1 tự theo dõi tối đa 45 giây. Tâm vật phải nằm trong cùng một vòng ở ít nhất 3/5 khung hình. Bán kính mặc định bằng nửa cạnh ngắn của vùng và chỉnh được trên web. Điều kiện tâm áp dụng cả khi tắt logic mờ.

## 3. Tập mờ và hàm thuộc

Mỗi đầu vào được chia thành 3 tập mờ. **Các tập chồng lên nhau có chủ đích**: một giá trị có thể thuộc nhiều tập cùng lúc, mỗi tập một mức từ 0 đến 1.

**conf** (hằng `CONF_*`)
| Tập | Dạng | Mốc |
|---|---|---|
| THẤP | hình thang | bằng 1 đến 0,30, giảm về 0 tại 0,50 |
| VỪA | tam giác | từ 0,40, đỉnh tại 0,55, về 0 tại 0,70 |
| CAO | hình thang | tăng từ 0,55, bằng 1 từ 0,75 |

**e** (hằng `E_*`)
| Tập | Dạng | Mốc |
|---|---|---|
| NHỎ | hình thang | bằng 1 đến 0,12, về 0 tại 0,28 |
| VỪA | tam giác | từ 0,15, đỉnh tại 0,35, về 0 tại 0,50 |
| LỚN | hình thang | tăng từ 0,40, bằng 1 từ 0,50 |

**Ví dụ conf = 0,60**: THẤP = 0 (đã vượt 0,50), VỪA = (0,70 − 0,60) / 0,15 = **0,67**, CAO = (0,60 − 0,55) / 0,20 = **0,25**. Nghĩa là "vừa nhiều, cao một chút, không thấp".

## 4. Chín luật (phép VÀ lấy MIN)

|               | e NHỎ    | e VỪA  | e LỚN    |
| ------------- | -------- | ------ | -------- |
| **conf THẤP** | REJECT   | REJECT | REJECT   |
| **conf VỪA**  | VERIFY   | VERIFY | REJECT   |
| **conf CAO**  | **PICK** | VERIFY | **PICK** |

- **REJECT**: bỏ qua, không gắp.
- **VERIFY**: chưa chắc, giữ băng tải và nhận diện lại.
- **PICK**: gắp.

Luật 9 (conf CAO và e LỚN thì PICK) là chủ ý: vùng gắp rộng nên vật lệch tâm vẫn gắp được nếu model rất chắc.

Mức kích hoạt của một luật = MIN của hai điều kiện. Ví dụ conf VỪA = 0,67 và e NHỎ = 1 thì luật 4 (VERIFY) kích hoạt ở mức 0,67.

## 5. Bốn bước Mamdani trong code

1. **Mờ hóa**: đổi `conf`, `e` thành mức thuộc vào 6 tập mờ.
2. **Áp luật**: tính mức kích hoạt của 9 luật.
3. **Hợp kết quả**: mỗi luật "cắt" tập mờ đầu ra (REJECT / VERIFY / PICK) ở mức kích hoạt của nó, rồi lấy MAX các tập đã cắt.
4. **Giải mờ (centroid)**: lấy trọng tâm vùng diện tích trên 101 điểm R = 0..100, ra một số duy nhất `R`.

**Tập mờ đầu ra R** (hằng `R_*`): REJECT (hình thang 0, 0, 20, 40), VERIFY (tam giác 30, 50, 70), PICK (hình thang 60, 78, 100, 100).

## 6. Đổi điểm R thành hành động

| R              | Hành động | Việc robot làm                             |
| -------------- | --------- | ------------------------------------------ |
| ≥ 70           | PICK      | gửi lệnh gắp cho robot                     |
| 40 đến dưới 70 | VERIFY    | giữ băng tải, nhận diện lại (tối đa 2 lần) |
| < 40           | REJECT    | không gắp, giữ băng tải chờ bấm "Bỏ qua"   |

Hai ngưỡng 70 và 40 chỉnh được trên web (thanh trượt PICK và VERIFY).

## 7. Cổng an toàn (ngoài logic mờ)

- Nếu `e > 0,95` (vật gần như sát biên vùng) thì REJECT luôn, dù R cao.
- Nếu `conf` thấp hơn "ngưỡng tin cậy tối thiểu" trên web (mặc định 0,20) thì không xét mờ, REJECT luôn.

## 8. Ví dụ tính

| conf | e    | R    | Hành động | Lý do                            |
| ---- | ---- | ---- | --------- | -------------------------------- |
| 0,90 | 0,0  | 84,3 | PICK      | tin cậy cao, đúng tâm            |
| 0,55 | 0,1  | 50,0 | VERIFY    | tin cậy vừa, cần xem lại         |
| 0,30 | 0,0  | 15,8 | REJECT    | tin cậy thấp                     |
| 0,80 | 0,97 | 84,3 | REJECT    | bị cổng an toàn chặn vì e > 0,95 |

## 9. Chỉnh khi model thay đổi

Các mốc `CONF_*` hiện đặt cho model có confidence khoảng 0,3 đến 0,9. Khi train lại với nhiều ảnh hơn và confidence cao lên, bạn dời các mốc lên cho khớp. Mỗi lần suy luận được ghi vào `data/fuzzy_log.csv` (thời gian, class, vùng, conf, e, R, hành động), dùng để vẽ đồ thị hoặc chép vào báo cáo.
