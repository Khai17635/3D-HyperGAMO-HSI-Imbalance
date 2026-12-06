# Ghi chú về phạm vi khôi phục

## Các chi tiết được đối chiếu trực tiếp

Những phần sau khớp với luận văn và/hoặc kho công bố `mhaut/3D-HyperGAMO` tại commit `3f92889aec4a7e2c8f7a2db4c8a9bf167f296f5e`:

- ánh xạ nhãn của file DIP sang 16 nhãn Indian Pines;
- điều kiện train của giao thức B: `DIP > 0`, `GT > 0`, `DIP == GT`;
- 5.528 mẫu train, 4.721 mẫu test và số mẫu từng lớp;
- PCA 40 thành phần, patch 11 × 11;
- kiến trúc classifier/discriminator Conv3D → Conv2D → GlobalAveragePooling;
- kiến trúc CFMU, đặc trưng 784 chiều và PGU trộn lồi support cùng lớp;
- batch 100, latent 100, Adam 0.0002, beta_1 0.5, 8.000 update classifier;
- 15 head, không sinh thêm lớp Soybean-mintill (ID 11);
- đối chứng C-real-only giữ vị trí đồng hồ Adam của lịch 34 route nhưng thay batch giả bằng batch thật;
- V2: anchor đều, ba láng giềng cùng lớp, giữ 80% anchor;
- V3-A: `logit - beta * standardized_distance`;
- learning rate và số update đóng băng của ba baseline.

`prepare_data.py` đã được kiểm tra trực tiếp trên ba file `.mat` của kho dữ liệu công bố và tái tạo đúng toàn bộ số đếm trong Bảng 3.1–3.2.

## Các quyết định cài đặt lại

Các file thực nghiệm riêng của nhóm không có trong tài liệu đính kèm. Vì vậy các chi tiết dưới đây là cài đặt lại hợp lý và có thể khiến kết quả số khác bảng trong luận văn:

- PCA và MinMaxScaler đều được fit chỉ trên 5.528 phổ tại tâm train để tránh rò rỉ. Luận văn xác nhận PCA train-only nhưng không mô tả rõ miền fit của scaler.
- Sampler của baseline được viết lại theo ngân sách optimizer update. ROS lấy lớp đều và lấy support có hoàn lại.
- Dữ liệu thật của GAN được xáo lại khi hết một lượt; mã gốc công bố chỉ xáo một lần trước vòng lặp.
- Random seed của NumPy/TensorFlow được cố định, nhưng GPU, Dropout và phiên bản thư viện vẫn có thể gây sai khác số học.
- Các checkpoint cũ, trace batch, hash trọng số và trạng thái RNG của các lần chạy trong luận văn không thể tái tạo từ file Word.

## Khác biệt có chủ ý so với mã công bố năm 2021

- Nhãn classifier giữ nguyên thứ tự ID 1–16 để đọc kết quả trực tiếp; mã công bố sắp lớp theo số mẫu trước khi train.
- Không đọc test định kỳ trong lúc train. Test chỉ được mở ở cuối, hoặc bỏ hoàn toàn bằng `--skip-test`.
- Dùng `tf.GradientTape` và API TensorFlow 2.20 thay cho `train_on_batch`/Keras cũ.
- Mã lưu riêng classifier dùng cho suy luận và một checkpoint chứa các mạng GAN.

Nếu tìm lại được notebook/checkpoint cũ, hãy giữ chúng như nguồn chuẩn và dùng project này để so sánh kiến trúc, giao thức và tái chạy thí nghiệm.

