# Consult Score

Model đánh giá chất lượng tin nhắn tư vấn của nhân viên, thang 1–5.

| Điểm | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Nhãn | Kém | Cần cải thiện | Đạt | Tốt | Chuyên nghiệp |

## Chạy

Cần Python 3.10–3.12 và [Git LFS](https://git-lfs.com).

```bash
git lfs install
git clone https://github.com/robertspace/consult-score.git
cd consult-score
.\start.bat      # Windows
sh start.sh      # macOS / Linux
```

Lần đầu script tự cài thư viện và giải nén model. Server chạy ở http://localhost:8104, thử trực tiếp tại `/docs`.

## API

`POST /analyze`

```json
{ "message": "Dạ em xin lỗi anh vì sự bất tiện này, em kiểm tra đơn và báo lại anh trong 15 phút ạ" }
```

```json
{ "predicted_score": 5, "predicted_label": "Chuyên nghiệp", "confidence": 0.98, "latency_ms": 110 }
```

`GET /health` kiểm tra trạng thái.

## Train lại

Đặt dữ liệu CSV vào `data/` (xem `data/README.md`), rồi:

```bash
venv/bin/python augment_dataset.py
venv/bin/python train.py
cd model && zip -r ../model.zip . && cd ..
```

Lần train gần nhất: accuracy 0,90, lệch tối đa 1 điểm 99,8%.
