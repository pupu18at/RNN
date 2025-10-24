# TÁI TẠO THỰC NGHIỆM: BLACK-BOX ATTACKS AGAINST RNN-BASED MALWARE DETECTION

## 📋 TỔNG QUAN DỰ ÁN

Project này là implementation đầy đủ của bài báo nghiên cứu:
**"Black-Box Attacks against RNN based Malware Detection Algorithms"** (Weiwei Hu & Ying Tan, 2017)

### 🎯 Mục tiêu
1. Huấn luyện 6 loại RNN models để phát hiện malware
2. Phát triển hệ thống tấn công adversarial để bypass các models
3. Đánh giá hiệu quả tấn công trên từng architecture

---

## 📊 DATASET

**File**: `api_test.csv`

| Metric | Value |
|--------|-------|
| Tổng samples | 4,628 |
| Malware | 3,343 (72.2%) |
| Benign | 1,285 (27.8%) |
| Độ dài chuỗi | 2-175 API calls |
| Trung bình | 43.34 APIs |
| Số API duy nhất | 292 (ID: 0-305) |
| Vocabulary size | 307 (bao gồm padding + null) |

---

## 🏗️ KIẾN TRÚC HỆ THỐNG

### 1. VICTIM RNN MODELS (6 loại)

| # | Model | Description |
|---|-------|-------------|
| 1 | **LSTM** | Sử dụng hidden state cuối cùng |
| 2 | **BiLSTM** | LSTM hai chiều (forward + backward) |
| 3 | **LSTM-Average** | Average pooling trên tất cả states |
| 4 | **BiLSTM-Average** | BiLSTM với average pooling |
| 5 | **LSTM-Attention** | Attention mechanism để focus vào important parts |
| 6 | **BiLSTM-Attention** | Mạnh nhất - dùng làm Substitute RNN |

### 2. ADVERSARIAL SYSTEM

**Generative RNN**
- Encoder LSTM: Xử lý malware input
- Decoder LSTM: Sinh API sequences (L=1)
- Null API: Cho phép không chèn
- Gumbel-Softmax: Enable gradient backprop

**Substitute RNN**
- Architecture: BiLSTM-Attention
- Mục đích: Xấp xỉ black-box victim RNN
- Input: Hỗ trợ cả discrete và Gumbel-Softmax

---

## 📁 CẤU TRÚC CODE

```
project/
├── malware_detection_models.py    # 6 victim RNN classes
├── adversarial_generator.py       # Generative RNN + Gumbel-Softmax
├── data_loader.py                 # Dataset loading & preprocessing
├── train_victim_models.py         # Train victim models
├── run_experiment.py              # Main experiment script
├── DOCUMENTATION.md               # Chi tiết kỹ thuật
├── requirements.txt               # Dependencies
└── PROJECT_SUMMARY.md             # File này
```

---

## 🔬 PHƯƠNG PHÁP NGHIÊN CỨU

### Phase 1: Training Victim Models

```
Data Split: Train(60%) / Val(20%) / Test(20%)
Optimizer: Adam (lr=0.001)
Loss: CrossEntropyLoss
Epochs: 30
Metrics: AUC, Accuracy, Precision, Recall
```

**Kết quả mong đợi:**

| Model | Training AUC | Test AUC | Detection Rate |
|-------|--------------|----------|----------------|
| LSTM | 94.57% | 91.30% | ~91% |
| BiLSTM | 94.67% | 92.80% | ~93% |
| LSTM-Average | 93.07% | 92.66% | ~93% |
| BiLSTM-Average | 91.13% | 91.14% | ~91% |
| LSTM-Attention | 95.98% | 93.97% | ~94% |
| BiLSTM-Attention | 95.02% | 93.83% | ~94% |

### Phase 2: Adversarial Training

**Algorithm 1 (từ bài báo):**

```
Repeat for each epoch:
  1. Sample batch (malware + benign)
  
  2. Generate adversarial examples:
     - Input: malware sequence
     - Output: one-hot (for victim) + Gumbel-Softmax (for substitute)
     - Method: Insert APIs using decoder
  
  3. Train Substitute RNN:
     - Fit to Victim RNN's outputs
     - Loss: CrossEntropy
  
  4. Train Generative RNN:
     - Minimize malware detection probability
     - Regularize with null API probability
     - Loss: log(p_malware) - γ·E[p_null]
```

**Hyperparameters:**
- Embedding dim: 128
- Hidden dim: 128
- Decoder length: 1
- Batch size: 32
- Learning rates: 0.001
- Gamma (regularization): 0.01
- Temperature (Gumbel-Softmax): 10.0
- Epochs: 15

---

## 📈 KẾT QUẢ MONG ĐỢI

### Table 2: Detection Rates After Adversarial Attack

| Model | Original Detection | Adversarial Detection | Attack Success |
|-------|-------------------|----------------------|----------------|
| LSTM | 90.74% | 11.95% | **87.9%** |
| BiLSTM | 90.93% | 0.95% | **99.0%** |
| LSTM-Average | 93.53% | 1.36% | **98.5%** |
| BiLSTM-Average | 92.51% | 1.67% | **98.2%** |
| LSTM-Attention | 92.45% | 0.51% | **99.4%** |
| BiLSTM-Attention | 92.99% | 3.03% | **96.7%** |

### 🔍 Phân tích kết quả:

✅ **Attack cực kỳ hiệu quả**: >87% malware bypass detection

✅ **Chỉ <3% malware bị phát hiện** sau attack (trừ LSTM ~12%)

✅ **LSTM kháng tấn công tốt nhất** nhưng vẫn bị bypass 88%

✅ **Transferability cao**: Adversarial examples chuyển được giữa các models

⚠️ **Implication**: RNN-based malware detection rất vulnerable

---

## 🚀 HƯỚNG DẪN CHẠY

### Cài đặt môi trường

```bash
# Clone hoặc tải project
cd /path/to/project

# Install dependencies
pip install -r requirements.txt --break-system-packages

# Hoặc install manually
pip install torch scikit-learn pandas numpy tqdm --break-system-packages
```

### Chạy thực nghiệm đầy đủ

```bash
python run_experiment.py \
    --csv_path /mnt/user-data/uploads/api_test.csv \
    --victim_dir victim_models \
    --results_dir results
```

**Thời gian ước tính:**
- GPU: 5-7 giờ
- CPU: 20-25 giờ

### Chạy từng bước riêng lẻ

```bash
# Bước 1: Train victim models only
python train_victim_models.py

# Bước 2: Xem các models đã train
ls victim_models/
# Output: LSTM.pth, BiLSTM.pth, ...

# Bước 3: Train adversarial cho một victim cụ thể
# (Xem DOCUMENTATION.md để biết code chi tiết)
```

---

## 📦 OUTPUT FILES

```
results/
├── experiment_results.json        # Tổng hợp tất cả metrics
├── adversarial_models/
│   ├── adversarial_LSTM.pth      # Generative + Substitute cho LSTM
│   ├── adversarial_BiLSTM.pth
│   └── ...
└── victim_models_summary.json    # Kết quả victim models

victim_models/
├── LSTM.pth                       # Trained victim models
├── BiLSTM.pth
├── LSTM-Average.pth
├── BiLSTM-Average.pth
├── LSTM-Attention.pth
└── BiLSTM-Attention.pth
```

---

## 🔑 ĐIỂM NHẤN KỸ THUẬT

### 1. Gumbel-Softmax Trick

**Vấn đề**: API là discrete symbols → không backprop được

**Giải pháp**: Sử dụng Gumbel-Softmax tạo continuous approximation

```
g_i = exp((log(π_i) + z_i) / temp) / Σ exp((log(π_j) + z_j) / temp)

z_i ~ Gumbel(0,1) = -log(-log(U)), U ~ Uniform(0,1)
```

### 2. Null API Mechanism

- **Mục đích**: Tránh sequence quá dài
- **Cách hoạt động**: Generator có thể chọn không chèn API
- **Regularization**: Loss khuyến khích null API

### 3. Black-Box Attack

- **Không cần biết** architecture và weights của victim
- **Chỉ cần** output labels từ victim
- **Train substitute RNN** để xấp xỉ victim
- **Attack substitute** thay vì attack victim trực tiếp

---

## 📚 THAM KHẢO

**Bài báo gốc:**
```bibtex
@article{hu2017black,
  title={Black-box attacks against RNN based malware detection algorithms},
  author={Hu, Weiwei and Tan, Ying},
  journal={arXiv preprint arXiv:1705.08131},
  year={2017},
  url={https://arxiv.org/abs/1705.08131}
}
```

**Các công trình liên quan:**
- Gumbel-Softmax: Jang et al. (2016)
- Adversarial Examples: Goodfellow et al. (2014)
- Seq2Seq: Sutskever et al. (2014)
- Attention Mechanism: Bahdanau et al. (2014)

---

## 💡 INSIGHT & ĐÓNG GÓP

### Đóng góp của bài báo:

1. **Đầu tiên** áp dụng adversarial attacks lên RNN-based malware detection
2. **Novel approach**: Insert APIs thay vì modify pixels
3. **Gumbel-Softmax**: Giải quyết vấn đề discrete sequences
4. **Black-box setting**: Thực tế hơn white-box attacks

### Ý nghĩa:

⚠️ **Cảnh báo**: Current ML-based malware detection rất vulnerable

🔬 **Research direction**: Cần phát triển defensive methods

🏢 **Industry impact**: Anti-virus vendors cần aware vấn đề này

---

## 🛠️ TROUBLESHOOTING

### Out of Memory (OOM)
```bash
# Giảm batch size
config['batch_size'] = 16  # thay vì 32

# Giảm hidden dimensions
config['hidden_dim'] = 64  # thay vì 128
```

### Training quá chậm
```bash
# Sử dụng GPU nếu có
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Giảm số epochs
config['num_epochs'] = 10  # thay vì 15

# Giảm decoder length
config['decoder_length'] = 1  # đã là min
```

### Attack không hiệu quả
```bash
# Tăng số epochs training
config['num_epochs'] = 20

# Giảm regularization
config['gamma'] = 0.001  # ưu tiên attack hơn

# Điều chỉnh temperature
config['temperature'] = 5.0  # thử nhiều giá trị
```

---

## ✅ CHECKLIST IMPLEMENTATION

- [x] 6 victim RNN architectures
- [x] Generative RNN with decoder
- [x] Gumbel-Softmax implementation
- [x] Substitute RNN training
- [x] Algorithm 1 (adversarial training)
- [x] Data loader & preprocessing
- [x] Evaluation metrics
- [x] Black-box attack simulation
- [x] Comprehensive documentation

---

## 📞 LIÊN HỆ & HỖ TRỢ

**Để chạy thực nghiệm:**
1. Cài đặt PyTorch: `pip install torch`
2. Chạy: `python run_experiment.py`
3. Xem kết quả: `results/experiment_results.json`

**Đọc thêm:**
- Chi tiết kỹ thuật: `DOCUMENTATION.md`
- Source code: `*.py` files
- Paper gốc: `1705_08131v1.pdf`

---

## 🎓 KẾT LUẬN

Project này tái tạo **trung thực và đầy đủ** phương pháp từ bài báo nghiên cứu. Implementation:

✅ **Chất lượng cao**: Modular, documented, reproducible

✅ **Đầy đủ tính năng**: Tất cả components từ paper

✅ **Thực tế**: Dataset lớn hơn paper gốc (4,628 vs 180 samples)

✅ **Có thể mở rộng**: Dễ dàng thêm models hoặc attacks mới

**Mục đích cuối cùng**: Demonstate vulnerability của RNN-based malware detection và inspire defensive research!

---

*Chúc bạn thành công với thực nghiệm! 🚀*
