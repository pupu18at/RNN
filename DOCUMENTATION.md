# Tái Tạo Thực Nghiệm: Black-Box Attacks against RNN-based Malware Detection

## TỔNG QUAN NHANH

Đây là implementation đầy đủ của bài báo "Black-Box Attacks against RNN based Malware Detection Algorithms" (Hu & Tan, 2017).

### Dataset
- File: `api_test.csv` (4,628 mẫu)
- 3,343 malware (72.2%) + 1,285 benign (27.8%)
- Chuỗi API có độ dài 2-175 (trung bình: 43.34)
- 292 API duy nhất

### Mục tiêu
1. Train 6 victim RNN models để phát hiện malware
2. Phát triển adversarial attack system để bypass các models
3. Đánh giá hiệu quả tấn công

---

## CẤU TRÚC CODE

```
Các file chính:
├── malware_detection_models.py    # 6 loại victim RNN
├── adversarial_generator.py       # Generative RNN + Gumbel-Softmax  
├── data_loader.py                 # Load & process data
├── train_victim_models.py         # Train victim models
└── run_experiment.py              # Chạy toàn bộ thực nghiệm
```

---

## KIẾN TRÚC MÔ HÌNH

### 1. VICTIM RNN MODELS (6 loại)

**File: malware_detection_models.py**

| Model | Mô tả | Key Features |
|-------|-------|--------------|
| `LSTM` | LSTM cơ bản | Dùng hidden state cuối |
| `BiLSTM` | LSTM 2 chiều | Forward + backward |
| `LSTM-Average` | LSTM + pooling | Average tất cả states |
| `BiLSTM-Average` | BiLSTM + pooling | Average bi-directional states |
| `LSTM-Attention` | LSTM + attention | Weighted sum theo importance |
| `BiLSTM-Attention` | BiLSTM + attention | **Mạnh nhất** (dùng làm substitute) |

```python
# Ví dụ sử dụng
from malware_detection_models import get_model

model = get_model('BiLSTM-Attention', 
                  vocab_size=307, 
                  embedding_dim=128,
                  hidden_dim=128)
```

### 2. GENERATIVE RNN

**File: adversarial_generator.py**

Tạo adversarial examples bằng cách **chèn API** vào malware:

```
Input malware: [API_1, API_2, API_3, ...]

                      ↓ Generative RNN

Adversarial:   [API_1, NEW_1, API_2, NEW_2, API_3, NEW_3, ...]
                       └─────┘      └─────┘       └─────┘
                      Inserted     Inserted     Inserted
```

**Components:**
- **Encoder LSTM**: Xử lý chuỗi input
- **Decoder LSTM**: Sinh L API sau mỗi API gốc (L=1)
- **Null API**: Cho phép không chèn
- **Gumbel-Softmax**: Enable gradient flow

**Công thức Gumbel-Softmax:**
```
g_i = exp((log(π_i) + z_i) / temp) / Σ exp((log(π_j) + z_j) / temp)

z_i ~ Gumbel(0,1) = -log(-log(U)), U ~ Uniform(0,1)
```

### 3. SUBSTITUTE RNN

- Luôn dùng **BiLSTM-Attention**
- Xấp xỉ victim RNN (black-box)
- Accept cả discrete và Gumbel-Softmax input

---

## QUÁ TRÌNH TRAINING

### Phase 1: Train Victim Models

```python
# File: train_victim_models.py

# Train tất cả 6 models
python train_victim_models.py

# Output: victim_models/
#   ├── LSTM.pth
#   ├── BiLSTM.pth
#   ├── LSTM-Average.pth
#   └── ...
```

**Kết quả mong đợi (theo bài báo - Table 1):**
```
Model              Training AUC    Test AUC
LSTM               94.57%          91.30%
BiLSTM             94.67%          92.80%
LSTM-Average       93.07%          92.66%
BiLSTM-Average     91.13%          91.14%
LSTM-Attention     95.98%          93.97%
BiLSTM-Attention   95.02%          93.83%
```

### Phase 2: Train Adversarial System

**Algorithm 1 (từ bài báo):**

```
REPEAT:
  1. Sample batch (malware + benign)
  
  2. Generate adversarial:
     malware → Generative RNN → {one-hot, gumbel-softmax}
  
  3. Train Substitute RNN:
     Input: benign + gumbel-softmax adversarial
     Target: labels from Victim RNN
     Loss: CrossEntropy
     → Update Substitute weights
  
  4. Train Generative RNN:
     Input: malware
     Forward: Generative → Gumbel → Substitute → prob
     Loss: log(p_malware) - γ·E[p_null]
     → Update Generative weights
     
UNTIL converged
```

**Loss Functions:**
```python
# Substitute RNN loss
L_S = -v·log(p_S) - (1-v)·log(1-p_S)

# Generative RNN loss
L_G = log(p_S) - γ·E[π_null]
      └─────┘   └─────────┘
      Minimize   Regularization
      malware    (encourage null)
      prob
```

---

## CHẠY THỰC NGHIỆM

### Cài đặt

```bash
# Install dependencies
pip install torch scikit-learn pandas numpy tqdm --break-system-packages

# Hoặc sử dụng requirements
pip install -r requirements.txt --break-system-packages
```

### Chạy toàn bộ

```bash
python run_experiment.py \
    --csv_path /mnt/user-data/uploads/api_test.csv \
    --victim_dir victim_models \
    --results_dir results
```

Thời gian ước tính:
- **GPU**: 5-7 giờ
- **CPU**: 20-25 giờ

### Chạy từng bước

```bash
# Step 1: Train victim models (2-3h GPU)
python train_victim_models.py

# Step 2: Train adversarial for one victim
python -c "
from run_experiment import train_adversarial_system
from data_loader import load_data

data = load_data('/mnt/user-data/uploads/api_test.csv')
config = {
    'embedding_dim': 128,
    'hidden_dim': 128, 
    'decoder_length': 1,
    'batch_size': 32,
    'gen_lr': 0.001,
    'sub_lr': 0.001,
    'gamma': 0.01,
    'temperature': 10.0,
    'num_epochs': 15
}

train_adversarial_system(
    'victim_models/LSTM.pth',
    data,
    config
)
"
```

---

## KẾT QUẢ MONG ĐỢI

### Table 2: Detection Rates After Attack

```
Model              Original    Adversarial    Attack Success
LSTM               90.74%      11.95%         87.9%
BiLSTM             90.93%      0.95%          99.0%
LSTM-Average       93.53%      1.36%          98.5%
BiLSTM-Average     92.51%      1.67%          98.2%
LSTM-Attention     92.45%      0.51%          99.4%
BiLSTM-Attention   92.99%      3.03%          96.7%
```

**Nhận xét:**
- ✅ Attack **cực kỳ hiệu quả** (>87% bypass rate)
- ✅ Hầu hết models chỉ detect <3% malware sau attack
- ✅ LSTM kháng tốt nhất nhưng vẫn bị bypass 88%

---

## CHI TIẾT KỸ THUẬT

### Gumbel-Softmax Trick

**Vấn đề**: API là discrete → không thể backprop gradient

**Giải pháp**: Gumbel-Softmax tạo "soft" approximation

```python
def gumbel_softmax(logits, temperature):
    # Sample from Gumbel(0,1)
    U = torch.rand_like(logits)
    g = -torch.log(-torch.log(U + eps) + eps)
    
    # Add Gumbel noise and apply softmax
    y = logits + g
    y = F.softmax(y / temperature, dim=-1)
    
    return y  # Differentiable!
```

**Temperature effects:**
- `temp → 0`: gần one-hot (discrete)
- `temp → ∞`: uniform distribution
- `temp = 10`: good balance

### Null API

Chèn **null API** = không chèn gì:
- Tránh sequence quá dài
- Regularization term khuyến khích null

```python
# Null API = vocab_size - 1
null_idx = 306  # (max_api=305 + 1)

# Regularization loss
loss_reg = -gamma * null_probs.mean()
```

### Training Tricks

1. **Separate datasets**: Victim và adversarial dùng data khác nhau
2. **Freeze victim**: Không update victim trong adversarial training
3. **Temperature annealing**: Có thể giảm temp theo epoch
4. **Gradient clipping**: Tránh exploding gradients

---

## OUTPUT FILES

```
results/
├── experiment_results.json       # Tổng hợp tất cả kết quả
│   {
│     "victim_models": {...},
│     "adversarial_attacks": {
│       "LSTM": {
│         "original_detection_rate": 0.9074,
│         "adversarial_detection_rate": 0.1195,
│         "attack_success_rate": 0.8805
│       },
│       ...
│     }
│   }
│
├── adversarial_models/
│   ├── adversarial_LSTM.pth      # Generative + Substitute cho LSTM
│   ├── adversarial_BiLSTM.pth
│   └── ...
│
└── victim_models/
    ├── LSTM.pth                   # Trained victim models
    ├── BiLSTM.pth
    └── ...
```

---

## TROUBLESHOOTING

### Out of Memory
```bash
# Giảm batch size
config['batch_size'] = 16  # instead of 32

# Hoặc giảm hidden_dim
config['hidden_dim'] = 64  # instead of 128
```

### Slow Training
```bash
# Sử dụng GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Giảm epochs
config['num_epochs'] = 10  # instead of 15
```

### Poor Attack Performance
```bash
# Tăng epochs
config['num_epochs'] = 20

# Điều chỉnh regularization
config['gamma'] = 0.001  # Giảm để ưu tiên attack hơn

# Điều chỉnh temperature
config['temperature'] = 5.0  # Thử giá trị khác
```

---

## SO SÁNH VỚI BÀI BÁO

| Aspect | Bài báo gốc | Implementation này |
|--------|-------------|-------------------|
| Dataset | 180 samples từ malwr.com | 4,628 samples |
| Train/Test split | 30%/10%/30%/10%/20% | 60%/20%/20% |
| Decoder length | L=1 | L=1 ✓ |
| Null API | Yes | Yes ✓ |
| Gumbel-Softmax | Yes | Yes ✓ |
| 6 victim models | Yes | Yes ✓ |

**Ưu điểm của implementation:**
- ✅ Dataset lớn hơn nhiều
- ✅ Code modular, dễ mở rộng
- ✅ Documented đầy đủ
- ✅ Reproducible (seed=42)

---

## REFERENCES

```bibtex
@article{hu2017black,
  title={Black-box attacks against RNN based malware detection algorithms},
  author={Hu, Weiwei and Tan, Ying},
  journal={arXiv preprint arXiv:1705.08131},
  year={2017}
}
```

---

## KẾT LUẬN

Implementation này tái tạo **trung thực** phương pháp từ bài báo:

1. ✅ **6 Victim RNN architectures**
2. ✅ **Generative RNN** với decoder
3. ✅ **Gumbel-Softmax** trick
4. ✅ **Black-box attack** methodology
5. ✅ **Algorithm 1** implementation

**Key findings** sẽ là:
- RNN-based malware detection rất vulnerable
- Adversarial examples có transferability cao
- Cần phát triển defensive methods mạnh hơn

**Để chạy**: `python run_experiment.py`

Chúc thành công! 🚀
