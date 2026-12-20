# Phân tích và trực quan hóa RT-IoT2022

Đồ án khảo sát cách đơn vị đo, bộ lọc và lấy mẫu ảnh hưởng đến việc đọc dữ liệu lưu lượng IoT. Quy trình gồm kiểm tra và tiền xử lý dữ liệu, phân tích B1–B3, năm thí nghiệm M1–M5 và dashboard Streamlit bốn trang.

## Cài đặt

Yêu cầu Git và Python 3.11. Các lệnh dưới đây chạy từ thư mục repo.

```powershell
git clone https://github.com/vile110196/trucquanduclieu_doancuoiki.git
cd trucquanduclieu_doancuoiki
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trong PyCharm, chọn interpreter `.venv/Scripts/python.exe`. Trên macOS hoặc Linux, dùng `python3.11 -m venv .venv` để tạo môi trường và `.venv/bin/python` cho các lệnh Python bên dưới.

## Chuẩn bị dữ liệu

Tải `rt-iot2022.zip`, đặt tại `data/raw/rt-iot2022.zip` và giữ nguyên dạng nén. ZIP chứa tệp `RT_IOT2022`. [RT-IoT2022, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/942/rt-iot2022)

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe --fail --location "https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip" --output data/raw/rt-iot2022.zip
Get-FileHash data/raw/rt-iot2022.zip -Algorithm SHA256
```

Trên macOS hoặc Linux, tạo thư mục bằng `mkdir -p data/raw` và dùng `curl` với cùng tùy chọn. Nếu đã có ZIP gốc, có thể sao chép trực tiếp vào đường dẫn trên. Bản dùng để đối chiếu kết quả có SHA-256 `bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e`, gồm 123.117 luồng và 12 nhãn. [Nguồn dữ liệu và giấy phép CC BY 4.0](https://doi.org/10.24432/C5P338)

## Chạy toàn bộ đồ án

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

`main.py` chạy bảy notebook theo thứ tự và lưu kết quả. Các bước bootstrap và lấy mẫu có thể mất vài phút tùy máy. `verify.py` đối chiếu số liệu và chạy kiểm thử dashboard. Sau lệnh cuối, mở [dashboard tại localhost:8501](http://localhost:8501).

Có thể mở từng notebook trong `notebooks/`, chọn kernel từ môi trường ảo và chạy theo thứ tự 01–07. Khi đã có đầu vào từ bước trước, dùng `python main.py --from-step 4 --to-step 5` để chạy một khoảng bước.

| Bước | Nội dung | Mã triển khai |
| --- | --- | --- |
| 01–03 | Nguồn, 84 trường phân tích, chất lượng dữ liệu và các phiên bản D0–D5 | `src/preprocessing.py`, `src/quality.py` |
| 04 | B1–B3, thống kê nhãn, giao thức và phân bố gói | `src/analysis.py` |
| 05 | M1–M3, thay đơn vị, lọc dịch vụ và độ nhạy với cực đại | `src/analysis.py` |
| 06 | M4, tương quan toàn tập và theo nhãn, bootstrap 500 lượt | `src/analysis.py` |
| 07 | M5, xác suất bỏ sót nhãn hiếm và so sánh 600 lượt lấy mẫu | `src/sampling.py` |

Khi chạy xong, bảng đã chuẩn hóa nằm trong `data/processed/flows.parquet`, bảng thống kê và nhật ký kiểm thử trong `results/`, hình trong `figures/`. Các thư mục này được sinh cục bộ.
