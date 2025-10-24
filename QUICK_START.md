# 🚀 QUICK START GUIDE

## Cài đặt nhanh

```bash
# 1. Cài đặt dependencies
pip install torch scikit-learn pandas numpy tqdm --break-system-packages

# 2. Chạy thực nghiệm
python run_experiment.py --csv_path api_test.csv
```

## Các file quan trọng

| File | Mô tả |
|------|-------|
| `PROJECT_SUMMARY.md` | Tổng quan dự án, kết quả mong đợi |
| `DOCUMENTATION.md` | Chi tiết kỹ thuật đầy đủ |
| `run_experiment.py` | Script chính để chạy thực nghiệm |
| `train_victim_models.py` | Train các victim RNN |
| `malware_detection_models.py` | 6 loại RNN models |
| `adversarial_generator.py` | Generative RNN + Gumbel-Softmax |
| `data_loader.py` | Load và xử lý data |

## Chạy từng bước

### Bước 1: Train Victim Models

```bash
python train_victim_models.py
```

**Output:**
- `victim_models/LSTM.pth`
- `victim_models/BiLSTM.pth`
- `victim_models/LSTM-Average.pth`
- `victim_models/BiLSTM-Average.pth`
- `victim_models/LSTM-Attention.pth`
- `victim_models/BiLSTM-Attention.pth`

**Thời gian:** 2-3 giờ (GPU) hoặc 8-10 giờ (CPU)

### Bước 2: Train Adversarial Systems

```bash
python run_experiment.py \
    --csv_path api_test.csv \
    --victim_dir victim_models \
    --results_dir results
```

**Output:**
- `results/experiment_results.json` - Kết quả tổng hợp
- `results/adversarial_models/` - Các adversarial models

**Thời gian:** 3-4 giờ (GPU) hoặc 12-15 giờ (CPU)

## Kết quả mong đợi

### Detection Rates sau Attack

| Model | Original | Adversarial | Success |
|-------|----------|-------------|---------|
| LSTM | ~91% | ~12% | ~88% |
| BiLSTM | ~93% | ~1% | ~99% |
| LSTM-Average | ~93% | ~1% | ~99% |
| BiLSTM-Average | ~91% | ~2% | ~98% |
| LSTM-Attention | ~94% | ~1% | ~99% |
| BiLSTM-Attention | ~94% | ~3% | ~97% |

## Troubleshooting

### Out of Memory
```python
# Trong run_experiment.py, sửa config:
config = {
    'batch_size': 16,  # Giảm từ 32
    'hidden_dim': 64,  # Giảm từ 128
}
```

### Training chậm
```bash
# Giảm epochs
config['num_epochs'] = 10  # thay vì 15-30
```

### CUDA không available
```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Nếu False, training sẽ chậm hơn nhưng vẫn chạy được
```

## Xem kết quả

```bash
# Xem tổng hợp
cat results/experiment_results.json

# Hoặc trong Python
import json
with open('results/experiment_results.json') as f:
    results = json.load(f)
    print(json.dumps(results, indent=2))
```

## Tùy chỉnh

### Thay đổi hyperparameters

```python
# Trong run_experiment.py
adversarial_config = {
    'embedding_dim': 128,      # Kích thước embedding
    'hidden_dim': 128,         # Kích thước hidden layer
    'decoder_length': 1,       # Số API chèn mỗi lần
    'batch_size': 32,          # Batch size
    'gen_lr': 0.001,          # Learning rate của generator
    'sub_lr': 0.001,          # Learning rate của substitute
    'gamma': 0.01,            # Regularization coefficient
    'temperature': 10.0,       # Gumbel-Softmax temperature
    'num_epochs': 15          # Số epochs
}
```

### Train với victim model cụ thể

```python
from run_experiment import train_adversarial_system
from data_loader import load_data

# Load data
data = load_data('api_test.csv')

# Config
config = {...}  # như trên

# Train cho LSTM victim
train_adversarial_system(
    victim_model_path='victim_models/LSTM.pth',
    data_dict=data,
    config=config,
    save_dir='my_adversarial_models'
)
```

## Đọc thêm

- **Paper gốc**: 1705_08131v1.pdf
- **Chi tiết kỹ thuật**: DOCUMENTATION.md
- **Tổng quan**: PROJECT_SUMMARY.md

## Liên hệ

Nếu có vấn đề:
1. Kiểm tra PyTorch đã cài đúng: `python -c "import torch"`
2. Kiểm tra file data tồn tại: `ls api_test.csv`
3. Xem log errors trong terminal

**Good luck! 🎯**
