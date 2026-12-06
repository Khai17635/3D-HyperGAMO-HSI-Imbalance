# Bộ mã dựng lại cho KLTN 3D-HyperGAMO

> **Trạng thái nộp source:** đây là bản phục hồi có kiểm thử, chưa phải source gốc đã tạo ra toàn bộ bảng/hình trong luận văn. Đọc [SUBMISSION_AUDIT.md](SUBMISSION_AUDIT.md) trước khi nộp.

Project này dựng lại pipeline được mô tả trong luận văn **“Nghiên cứu mô hình mạng sinh đối nghịch (GAN) và ứng dụng để giải quyết mất cân bằng dữ liệu ảnh”**. Mã nguồn phục vụ bộ dữ liệu Indian Pines và gồm:

Phần Streamlit demo được nhóm quản lý và chạy như một project riêng, nên không nằm trong package source mô hình này.

- giao thức B: 5.528 patch train, 4.721 patch test, 16 lớp;
- PCA 40 thành phần, patch `11 × 11 × 40 × 1`;
- ba baseline: CNN, CNN + Random Oversampling, CNN + Class Weight;
- 3D-HyperGAMO gốc, C-real-only clock matched, Matched ROS, Random-local, V2 Learned-local và V3-A distance bias;
- OA, AA, Macro-F1, G-mean, Kappa, NLL, Brier, F1 từng lớp và ma trận nhầm lẫn.

Đây là **bản cài đặt lại từ luận văn và mã công bố**, không phải các file thực nghiệm đã mất. Xem [RECONSTRUCTION_NOTES.md](RECONSTRUCTION_NOTES.md) để biết phần nào được khôi phục chính xác và phần nào là quyết định cài đặt lại.

## 1. Dữ liệu cần có

Đặt ba file sau trong cùng một Kaggle Dataset hoặc một thư mục con bất kỳ:

```text
indian_pines_corrected.mat
indian_pines_corrected_gt.mat
indianpines_disjoint_dset.mat
```

Mã sẽ tự tìm đệ quy bên dưới `--data-dir`. Trên Kaggle, đường dẫn thường là `/kaggle/input/<ten-dataset>`.

## 2. Chạy trên Kaggle

Bật GPU trong **Notebook options → Accelerator → GPU**, đưa project và bộ dữ liệu vào notebook, rồi chạy:

```bash
%cd /kaggle/working/gan_kltn_reconstructed
%pip install -q -e .

python prepare_data.py \
  --data-dir /kaggle/input/indian-pines \
  --output data/indian_pines_protocol_b.npz \
  --preprocessor data/preprocessor.joblib
```

Lệnh chuẩn bị dữ liệu phải in ra:

```text
train_size: 5528
test_size: 4721
dip_positive: 5689
dip_gt_zero: 151
dip_gt_mismatch: 10
```

Notebook mẫu nằm tại [notebooks/Kaggle_Run.ipynb](notebooks/Kaggle_Run.ipynb).

## 3. Huấn luyện ba baseline

Các lệnh sau dùng đúng learning rate và ngân sách update đã đóng băng trong luận văn:

```bash
python train_baseline.py --cache data/indian_pines_protocol_b.npz --method cnn --seed 42
python train_baseline.py --cache data/indian_pines_protocol_b.npz --method ros --seed 42
python train_baseline.py --cache data/indian_pines_protocol_b.npz --method class_weight --seed 42
```

Giá trị mặc định:

| Phương pháp | Learning rate | Số update |
|---|---:|---:|
| CNN | 0.0002 | 13.622 |
| CNN + ROS | 0.0005 | 27.244 |
| CNN + Class Weight | 0.0010 | 9.452 |

Chạy nhanh để kiểm tra code trước khi chạy đủ ngân sách:

```bash
python train_baseline.py \
  --cache data/indian_pines_protocol_b.npz \
  --method cnn --seed 42 --updates 10 --skip-test \
  --output-dir runs/smoke_baseline
```

## 4. Huấn luyện GAN, M4, V2 và V3-A

```bash
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant original --seed 42
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant clock_matched --seed 42
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant matched_ros --seed 42
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant random_local --seed 42
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant v2 --seed 42
python train_gan.py --cache data/indian_pines_protocol_b.npz --variant v3a --seed 42
```

Mặc định các nhánh dùng batch 100, Adam `lr=0.0002`, `beta_1=0.5`, latent 100 và 8.000 lần cập nhật classifier. V2/V3-A dùng microbatch 7 cho từng head, `k=3`, `rho=0.2`. Chạy smoke test:

```bash
python train_gan.py \
  --cache data/indian_pines_protocol_b.npz \
  --variant v2 --seed 42 --classifier-updates 2 --skip-test \
  --output-dir runs/smoke_v2
```

Chạy đủ ba seed bằng script:

```bash
bash scripts/run_all_seeds.sh data/indian_pines_protocol_b.npz
```

Mỗi run lưu `classifier.keras`, checkpoint, `config.json`, `history.json` và `test_metrics.json`. Khi còn phát triển mô hình, thêm `--skip-test` để giữ tập test khóa.

Gộp kết quả các seed thành bảng trung bình ± SD:

```bash
python summarize_results.py --runs-dir runs --output-dir summary
```

## 5. Đánh giá lại một classifier

```bash
python evaluate.py \
  --cache data/indian_pines_protocol_b.npz \
  --model runs/v2_seed_42/classifier.keras \
  --output-dir evaluation/v2_seed_42
```

Kết quả gồm JSON độ đo, CSV theo lớp, CSV ma trận nhầm lẫn và bản đồ dự đoán test dạng NumPy.

## 6. Cấu trúc chính

```text
gan_kltn/data.py       giao thức B, PCA, scaler, patch, dev split, k-NN
gan_kltn/models.py     classifier, discriminator, CFMU, PGU gốc/V2/V3-A
gan_kltn/metrics.py    toàn bộ độ đo đánh giá
train_baseline.py      ba baseline CNN
train_gan.py           Original GAN, M4, V2, V3-A
evaluate.py            đánh giá và xuất bằng chứng
summarize_results.py    gộp kết quả từng seed thành CSV
```

Môi trường mục tiêu theo luận văn: Python 3.12, TensorFlow/tf-keras 2.20.0 và NumPy 2.0.2.

