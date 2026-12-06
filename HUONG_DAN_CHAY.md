# HƯỚNG DẪN CHẠY SÁU NOTEBOOK KLTN

## 1. Chuẩn bị Kaggle

- Tạo Kaggle Dataset chứa toàn bộ thư mục `KLTN_NOTEBOOKS_THEO_BAO_CAO` hoặc file ZIP của gói này.
- Với notebook 1–4, thêm Dataset chứa:
  - `indian_pines_corrected.mat`
  - `indian_pines_corrected_gt.mat`
  - `indianpines_disjoint_dset.mat`
- Với notebook 5, thêm Dataset chứa:
  - `PaviaU.mat`
  - `PaviaU_gt.mat`
- Bật GPU trong `Notebook options -> Accelerator -> GPU` trước khi huấn luyện.

Các notebook tự tìm thư mục `_src` và dữ liệu dưới `/kaggle/input`. Nếu chạy cục bộ, đặt ba file Indian Pines trong `data_raw/` ở thư mục gốc của gói.

## 2. Thứ tự chạy

### Notebook 01 — khảo sát

Đọc dữ liệu, thống kê phân bố lớp, vẽ ảnh giả màu, ground truth và phổ trung bình. Notebook không train mô hình.

### Notebook 02 — giao thức B

Tạo Protocol B, fit PCA/MinMax trên tâm train, trích patch và kiểm toán overlap. Cache được lưu ở:

```text
/kaggle/working/kltn_work/data/indian_pines_protocol_b.npz
```

Kết quả đúng phải có 5.528 train, 4.721 test và patch `11 × 11 × 40 × 1`.

### Notebook 03 — CNN và GAN gốc

Chứa CNN, CNN + ROS, CNN + Class Weight, Original 3D-HyperGAMO và C-real-only clock matched.

Mặc định:

```python
RUN_FULL = False
```

để chạy smoke test. Đổi thành `True` để chạy đủ seed 42, 43, 44 và mở test ở cuối.

### Notebook 04 — V2 và đối chứng

Chạy Original GAN trong M4, Matched ROS, Random-local, V2 Learned-local và V3-A. Source endpoint nguyên trạng nằm trong `_src/exact_kaggle`.

Đổi `RUN_FULL=True` để chạy đủ ba seed. Không dùng kết quả smoke làm số liệu báo cáo.

### Notebook 05 — Pavia

Notebook độc lập, so sánh Original GAN và V2 trên Pavia University. Chạy smoke trước, sau đó tắt smoke theo hướng dẫn ngay trong notebook. Full run mới được dùng để kết luận.

### Notebook 06 — demo

Đây là notebook khung. Chép project Streamlit riêng của nhóm vào thư mục `demo/`, sửa `DEMO_DIR`, rồi chạy lệnh Streamlit. Gói hiện tại không giả lập hoặc viết thay source demo đã mất.

## 3. Kết quả

Notebook 3–4 lưu run trong `/kaggle/working/kltn_work/runs`. Mỗi run đầy đủ gồm classifier, checkpoint, config, history và `test_metrics.json`.

Notebook Pavia lưu kết quả, checkpoint và bảng tổng hợp theo cấu hình được mô tả trong chính notebook.

## 4. Phạm vi

Sáu notebook được sắp theo nội dung báo cáo, không phải lịch sử version. Mã M4/V2/V3-A nguyên trạng được giữ trong `_src/exact_kaggle`; project chạy thống nhất được giữ trong `_src/indian_pines_project`. Demo được nhóm thêm sau như đã thống nhất.
