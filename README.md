# Consult Score — chấm chất lượng tin nhắn tư vấn

PhoBERT (`vinai/phobert-base`) fine-tune để chấm **một tin nhắn của nhân viên tư vấn** theo thang 1–5. Chạy local trên CPU, phục vụ qua API FastAPI ở cổng `8104`.

| Điểm | Nhãn |
| --- | --- |
| 1 | Kém (cộc lốc, chửi tục, đe doạ, quấy rối) |
| 2 | Cần cải thiện |
| 3 | Đạt |
| 4 | Tốt |
| 5 | Chuyên nghiệp |

> **Trạng thái model:** repo **chưa có** `model.zip` (checkpoint đã train, ~430 MB). Khi có file, đặt vào thư mục gốc repo rồi commit bằng Git LFS (đã cấu hình sẵn trong `.gitattributes`):
>
> ```bash
> git lfs install
> git add model.zip && git commit -m "feat: add trained checkpoint" && git push
> ```
>
> Sau đó các bước bên dưới chạy được ngay từ một bản clone mới.

## Yêu cầu

- Python 3.10 – 3.12
- [Git LFS](https://git-lfs.com)
- ~1,5 GB ổ đĩa, ~1 GB RAM khi chạy
- Không cần GPU để chạy; GPU NVIDIA chỉ cần khi train lại

## Cài đặt và chạy (từng bước)

### 1. Clone repo kèm model

```bash
git lfs install
git clone https://github.com/robertspace/consult-score.git
cd consult-score
```

`model.zip` phải nặng ~430 MB. Nếu chỉ vài trăm byte, chạy `git lfs pull`.

### 2. Chạy server

Lần chạy đầu script tự tạo `venv/`, cài thư viện và giải nén `model.zip` vào `model/`. Các lần sau chỉ khởi động server.

**Windows:**

```powershell
.\start.bat
```

(Trong cmd gõ `start.bat`, hoặc nhấp đúp file trong Explorer.)

**macOS / Linux:**

```bash
sh start.sh
```

Thấy `Uvicorn running on http://0.0.0.0:8104` là xong.

<details>
<summary>Cài thủ công (không dùng script)</summary>

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -c "import zipfile; zipfile.ZipFile('model.zip').extractall('model')"
python server.py
```

</details>

### 3. Gọi thử

```bash
curl http://localhost:8104/health
```

**PowerShell:**

```powershell
$body = @{ message = "Dạ em xin lỗi anh vì sự bất tiện này, em kiểm tra đơn và báo lại anh trong 15 phút ạ" } | ConvertTo-Json
Invoke-RestMethod http://localhost:8104/analyze -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

**macOS / Linux:**

```bash
curl -s http://localhost:8104/analyze -H "Content-Type: application/json" \
  -d '{"message": "Dạ em xin lỗi anh vì sự bất tiện này, em kiểm tra đơn và báo lại anh trong 15 phút ạ"}'
```

Hoặc mở http://localhost:8104/docs để thử trên trình duyệt.

## API

### `POST /analyze`

Request: `{ "message": "<tin nhắn của nhân viên>" }` (tối đa 128 token, phần dư bị cắt).

Response:

```json
{
  "message": "Dạ em xin lỗi anh vì sự bất tiện này...",
  "predicted_score": 5,
  "predicted_label": "Chuyên nghiệp",
  "confidence": 0.98,
  "score_distribution": {"1": 0.0, "2": 0.0, "3": 0.01, "4": 0.01, "5": 0.98},
  "label_distribution": {"Kém": 0.0, "Cần cải thiện": 0.0, "Đạt": 0.01, "Tốt": 0.01, "Chuyên nghiệp": 0.98},
  "latency_ms": 110
}
```

### `GET /health`

Trả `status`, `model_loaded`, `model_path`, `device`.

## Train lại model

Dữ liệu train **không nằm trong repo**. Đặt các file CSV vào thư mục `data/`:

| File | Nội dung | Cột |
| --- | --- | --- |
| `data.csv` | ~30K tin gốc đã chấm | `tin_nhan`, `diem` |
| `customer_success_negative_agent_messages_10k.csv` | Tin điểm 1–2 | `message`, `score` (tuỳ chọn `is_agent_message`) |
| `customer_success_positive_agent_messages_score_4_5_10k.csv` | Tin điểm 4–5 | `message`, `score` (tuỳ chọn `is_agent_message`) |

Các mẫu chửi tục / đe doạ / quấy rối được sinh tự động từ `seed_bad_samples.py`.

```bash
# 1. Gộp dữ liệu -> data/data_augmented.csv (~50K mẫu)
venv/bin/python augment_dataset.py          # Windows: venv\Scripts\python.exe augment_dataset.py

# 2. (Nếu có GPU NVIDIA) thay torch CPU bằng bản CUDA
venv/bin/python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124

# 3. Train -> checkpoint tốt nhất lưu vào model/, số liệu vào metrics.json, training_history.json
venv/bin/python train.py
```

Cấu hình mặc định: 8 epoch, batch 16 × accum 2, `max_length=128`, lr 2e-5 (~100–120 phút trên RTX 3050 6GB). Train xong, đóng gói lại để commit:

```bash
cd model && zip -r ../model.zip . && cd ..    # Windows: Compress-Archive model\* model.zip -Force
```

### Kết quả lần train gần nhất

- Accuracy 0,9009 · F1 weighted 0,9008 · MAE 0,1012
- Lệch tối đa 1 điểm: 99,8%
- Ca đặc biệt (chửi tục, đe doạ, quấy rối): 23/23

Chi tiết trong `metrics.json` và `training_history.json`.

## Cấu trúc repo

| File | Vai trò |
| --- | --- |
| `server.py` | API FastAPI |
| `start.bat` / `start.sh` | Cài lần đầu + chạy server local |
| `train.py` | Train PhoBERT, lưu checkpoint tốt nhất vào `model/` |
| `augment_dataset.py` | Gộp 3 nguồn CSV + mẫu xấu sinh tự động |
| `seed_bad_samples.py` | Sinh mẫu chửi tục / đe doạ / quấy rối (điểm 1–2) |
| `install.sh` / `uninstall.sh` | Tuỳ chọn: cài thành service nền (launchd / systemd) |

## Xử lý sự cố

| Triệu chứng | Cách xử lý |
| --- | --- |
| `model not found` | Chưa có `model.zip` trong repo (xem mục Trạng thái model) hoặc chưa train |
| `model.zip is a Git LFS pointer` | `git lfs install && git lfs pull` |
| Cổng 8104 bị chiếm | Windows: `netstat -ano \| findstr :8104` · macOS/Linux: `lsof -i :8104` |
| Cài lại từ đầu | Xoá `venv/` và `model/` rồi chạy lại `start` |
