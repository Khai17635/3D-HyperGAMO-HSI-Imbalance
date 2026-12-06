# 3D-HyperGAMO-HSI-Imbalance

Mã nguồn và bộ notebook thực nghiệm cho khóa luận tốt nghiệp về xử lý mất cân bằng lớp trong phân loại ảnh siêu phổ (Hyperspectral Imaging - HSI) bằng **3D-HyperGAMO** trên bộ dữ liệu **Indian Pines** và **Pavia University**.

> **Lưu ý:** Repository này chỉ bao gồm mã nguồn và các notebook thực nghiệm; không đi kèm file ứng dụng demo.

---

## 1. Chuẩn bị Kaggle và dữ liệu

1. Tạo một **Kaggle Dataset** chứa toàn bộ thư mục `KLTN_NOTEBOOKS_THEO_BAO_CAO` (hoặc file ZIP của gói này). Các notebook sẽ tự động dò tìm thư mục `_src` và dữ liệu dưới `/kaggle/input`.
2. Thêm dữ liệu đầu vào tương ứng với từng nhóm notebook:
   - **Notebook 01–04 (Indian Pines):**
     - `indian_pines_corrected.mat`
     - `indian_pines_corrected_gt.mat`
     - `indianpines_disjoint_dset.mat`
   - **Notebook 05 (Pavia University):**
     - `PaviaU.mat`
     - `PaviaU_gt.mat`
3. Trong Kaggle Notebook, bật GPU tại **Notebook options -> Accelerator -> GPU** trước khi huấn luyện.
4. **Nếu chạy cục bộ (local):** Đặt ba file dữ liệu Indian Pines vào thư mục `data_raw/` ngay tại thư mục gốc của gói.

---

## 2. Thứ tự chạy notebook

- **Notebook 01 — Khảo sát dữ liệu**
  Đọc dữ liệu đầu vào, thống kê phân bố lớp, vẽ ảnh giả màu, bản đồ ground truth và phổ trung bình. Notebook này không huấn luyện mô hình.

- **Notebook 02 — Giao thức B (Protocol B)**
  Khởi tạo Protocol B, fit PCA/MinMax trên tâm tập train, trích patch và kiểm toán overlap. Cache lưu tại:
  `/kaggle/working/kltn_work/data/indian_pines_protocol_b.npz`
  Kết quả chuẩn phải có **5.528** mẫu train, **4.721** mẫu test và kích thước patch **11 × 11 × 40 × 1**.

- **Notebook 03 — CNN và GAN gốc**
  Gồm các cấu hình: `CNN`, `CNN + ROS`, `CNN + Class Weight`, `Original 3D-HyperGAMO` và `C-real-only clock matched`.
  Mặc định đặt `RUN_FULL = False` để chạy smoke test. Đổi sang `RUN_FULL = True` để chạy đủ các seed `42`, `43`, `44` và mở đánh giá test ở cuối.

- **Notebook 04 — V2 và đối chứng**
  Chạy `Original GAN` trong M4, `Matched ROS`, `Random-local`, `V2 Learned-local` và `V3-A`. Source endpoint nguyên trạng nằm trong `_src/exact_kaggle`.
  Đổi `RUN_FULL = True` để chạy đủ ba seed. Không dùng kết quả smoke test làm số liệu báo cáo.

- **Notebook 05 — Thực nghiệm trên Pavia University**
  Notebook độc lập so sánh `Original GAN` và `V2` trên tập **Pavia University**. Chạy smoke test trước, sau đó tắt smoke test theo hướng dẫn ngay trong notebook. Chỉ dùng kết quả full run để đưa ra kết luận.

---

## 3. Kết quả đầu ra

- **Notebook 03–04:** Lưu các lần chạy tại `/kaggle/working/kltn_work/runs`. Mỗi run đầy đủ gồm `classifier`, `checkpoint`, `config`, `history` và `test_metrics.json`.
- **Notebook 05 (Pavia):** Lưu kết quả, checkpoint và bảng tổng hợp theo cấu hình được mô tả trực tiếp trong notebook.

---

## 4. Phạm vi và cấu trúc mã nguồn

- Các notebook được sắp xếp theo mạch nội dung báo cáo KLTN, không sắp theo lịch sử phiên bản.
- Mã nguồn **M4 / V2 / V3-A** nguyên trạng được giữ trong `_src/exact_kaggle`.
- Project chạy thống nhất được giữ trong `_src/indian_pines_project`.
