# Consult Score

Quality scoring model for customer service agent responses. It rates a single agent message on a 1–5 scale.

| Score | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Label | Poor | Needs improvement | Acceptable | Good | Professional |

## Run

Requires Python 3.10–3.12 and [Git LFS](https://git-lfs.com).

```bash
git lfs install
git clone https://github.com/robertspace/consult-score.git
cd consult-score
.\start.bat      # Windows
sh start.sh      # macOS / Linux
```

The first run installs dependencies and unpacks the model. The server listens on http://localhost:8104; try it interactively at `/docs`.

## API

`POST /analyze`

```json
{ "message": "Dạ em xin lỗi anh vì sự bất tiện này, em kiểm tra đơn và báo lại anh trong 15 phút ạ" }
```

```json
{ "predicted_score": 5, "predicted_label": "Chuyên nghiệp", "confidence": 0.98, "latency_ms": 110 }
```

`GET /health` reports status. Labels in the response are returned in Vietnamese.

## Retrain

Put the training CSV files in `data/` (see `data/README.md`), then:

```bash
venv/bin/python augment_dataset.py
venv/bin/python train.py
cd model && zip -r ../model.zip . && cd ..
```

Latest run: 0.90 accuracy, 99.8% of predictions within one point.
