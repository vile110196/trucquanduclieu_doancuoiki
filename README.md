# Phân tích và trực quan hóa dữ liệu RT-IoT2022

Đồ án dùng 7 notebook để đi từ ZIP gốc đến dữ liệu Parquet, phân tích B1–B7 và M1–M5, kiểm thử và dashboard. Tập thực nghiệm có 123.117 luồng, 83 đặc trưng và 12 nhãn.

## Chạy theo thứ tự 01–07

Mở notebook trong PyCharm hoặc Jupyter, chọn kernel Python 3.11 từ môi trường `.venv` đã cài bên dưới, rồi chọn **Run All**. Hoàn tất mỗi notebook trước khi sang bước kế tiếp.

| Notebook | Nội dung và đầu ra |
| --- | --- |
| [01 · Đọc dữ liệu](notebooks/01_Data_Understanding.ipynb) | Đọc ZIP, đối chiếu 85 cột gốc và xuất từ điển |
| [02 · Kiểm tra chất lượng](notebooks/02_Data_Quality_Assessment.ipynb) | Kiểm tra thiếu, trùng, xung đột nhãn, ngoại lai và thời lượng 0 |
| [03 · Tiền xử lý](notebooks/03_Data_Preprocessing.ipynb) | Đối chiếu D0–D1, kiểm tra tốc độ và tạo `data/processed/flows.parquet` |
| [04 · B1–B7](notebooks/04_Exploratory_Data_Analysis.ipynb) | Cơ cấu nhãn, giao thức, gói hai chiều, thời lượng, dịch vụ, mật độ và Pareto cổng đích |
| [05 · M1–M3](notebooks/05_M1_M3.ipynb) | Đổi đơn vị đo, lọc dịch vụ, so D1–D2 và phân tích luồng payload cực đại |
| [06 · M4 và M4.1](notebooks/06_M4.ipynb) | Tương quan, 500 lượt bootstrap và ba kịch bản xử lý thời lượng |
| [07 · M5](notebooks/07_M5.ipynb) | Xác suất bỏ sót nhãn hiếm, 600 lượt lấy mẫu và đo hiệu năng |

Notebook 01–03 cần ZIP gốc. Notebook 04–07 cần Parquet tạo ở bước 03. Các notebook gọi hàm phân tích dùng chung trong `src/`. Notebook 07 mất khoảng 10 phút trong lần chạy tham chiếu trên Windows.

## Cài đặt

Chạy từ PowerShell với Git và Python 3.11.

```powershell
git clone https://github.com/vile110196/trucquanduclieu_doancuoiki.git
Set-Location trucquanduclieu_doancuoiki
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trong PyCharm, chọn interpreter `.venv/Scripts/python.exe`. Nếu dùng JupyterLab riêng, cài thêm `jupyterlab` trong cùng môi trường và mở `.\.venv\Scripts\jupyter.exe lab` từ thư mục repo. Trên macOS hoặc Linux, tạo môi trường bằng `python3.11 -m venv .venv` và dùng `.venv/bin/python` cho các lệnh Python.

## Chuẩn bị ZIP dữ liệu

Nếu đã tải dữ liệu, đặt ZIP gốc tại `data/raw/rt-iot2022.zip`. ZIP chứa tệp `RT_IOT2022`. Có thể tải trực tiếp bằng PowerShell. [Trang dữ liệu UCI](https://archive.ics.uci.edu/dataset/942/rt-iot2022)

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe --fail --location "https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip" --output data/raw/rt-iot2022.zip
Get-FileHash data/raw/rt-iot2022.zip -Algorithm SHA256
```

ZIP dùng để đối chiếu có SHA-256 `bcaa24d62abbb1215be576d5cf9c02dfcb0bb7c4c2f5a00e03055afaa1ed109e`. Bộ dữ liệu được cấp phép CC BY 4.0. [Nguồn và DOI](https://doi.org/10.24432/C5P338)

## Chạy qua terminal và kiểm tra

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

`main.py` chạy notebook 01–07 và lưu kết quả hiển thị vào mỗi notebook. Có thể chạy riêng bước 04 bằng `python main.py --from-step 4 --to-step 4` khi đã có D1. `verify.py` ghi 22 ca kiểm thử trong `results/test_log.csv`. Dashboard có năm trang, mở theo URL terminal in ra, thường là [localhost:8501](http://localhost:8501).

## Biểu đồ và bảng kết quả

- **`figures/`** có 31 PNG phân tích xuất ở **900 DPI**. Hình ghi nhãn trục, đơn vị, nguồn, phạm vi và số luồng. Các hình có nhiều nhóm dùng chú giải. Lấy ảnh từ thư mục này để chèn vào báo cáo.
- **Trong notebook** có ảnh xem trước nhẹ hơn để cuộn và chạy dễ dàng. Các số liệu đầy đủ nằm trong `results/`, chẳng hạn `b4_duration.csv` đến `b7_ports.csv` cho B4–B7 và `m4_duration_delta.csv` cho M4.1.
- Repo lưu mã và notebook có thể chạy lại. Thư mục dữ liệu, ảnh 900 DPI và kết quả được tạo cục bộ theo các bước trên.
