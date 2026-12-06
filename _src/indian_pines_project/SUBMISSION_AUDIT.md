# Kiểm toán trước khi nộp source

**Trạng thái: CHƯA ĐỦ ĐIỀU KIỆN để tuyên bố đây là source gốc đã tạo ra toàn bộ kết quả trong luận văn.**

Project này là bản dựng lại có kiểm thử. Nó có thể dùng làm nền để phục hồi source, nhưng không nên được nộp dưới danh nghĩa các file thực nghiệm nguyên bản đã mất.

## Phần đã xác minh

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Giao thức B | Đạt | Tái tạo đúng 5.528 train, 4.721 test và số mẫu của 16 lớp |
| DIP remap | Đạt | 5.689 vị trí DIP; loại 151 vị trí GT=0 và 10 vị trí lệch nhãn |
| PCA/patch | Đạt về hình dạng | 40 thành phần; patch 11×11×40×1 |
| Kiến trúc classifier/D/CFMU/PGU | Đạt smoke test | TensorFlow 2.20 xây model và chạy gradient thành công |
| Lịch Original GAN | Đạt smoke test | 34 optimizer calls cho mỗi vòng có hai update classifier |
| Các nhánh chính | Đạt smoke test | CNN, ROS, Class Weight, Original, clock-matched, Matched ROS, Random-local, V2, V3-A |
| Lưu/nạp classifier và đánh giá | Đạt | Xuất metrics, per-class CSV, confusion matrix, prediction map |
| Unit test | Đạt | 2/2 test |

## Phần chưa xác minh hoặc chưa có

| Hạng mục trong luận văn | Trạng thái hiện tại | Việc cần làm trước khi tuyên bố tái lập đầy đủ |
|---|---|---|
| Kết quả đủ ba seed 42, 43, 44 | Chưa chạy đủ | Chạy toàn bộ ngân sách trên GPU và đối chiếu Bảng 5.1, 5.7, 5.12, 5.18 |
| Trọng số/checkpoint đã dùng trong luận văn | Không có | Tìm lại hoặc huấn luyện lại; ghi rõ trọng số mới không phải checkpoint gốc |
| Hash và bằng chứng khóa test | Không thể phục hồi từ Word | Dùng hash mới và lập manifest mới; không dùng hash mới thay cho hash được mô tả trong luận văn |
| Chẩn đoán 512 mẫu/lớp | Chưa cài đặt đầy đủ | Bổ sung script sinh mẫu, max-weight, support hiệu dụng, RMSE, variance ratio và nearest-neighbor ratio |
| Endpoint Learned vs Random-one-fixed | Chưa cài đặt | Bổ sung hai classifier endpoint với cùng trace ngẫu nhiên |
| V3-A pilot 200, resume và probe 840 quan sát | Chưa cài đặt | Bổ sung lưu/restored RNG, optimizer slots, beta, probe và margin check |
| Streamlit demo 1.67.0 | Ngoài phạm vi package này | Nhóm xác nhận demo chạy và nộp riêng; không xem đây là lỗi thiếu của source mô hình |
| Hình 5.1–5.20 | Chưa tái tạo | Bổ sung script vẽ từ artifact mới và đối chiếu với luận văn |
| Mã Kaggle cũ của nhóm | Chưa được cung cấp | Cần URL notebook cụ thể hoặc file `.ipynb`, không phải `https://www.kaggle.com/` |

## Những điểm có thể làm kết quả số khác luận văn

1. Luận văn chỉ xác nhận PCA fit trên train; miền fit của MinMaxScaler không được ghi rõ. Bản dựng lại fit cả PCA và scaler trên tâm train để tránh rò rỉ.
2. Trace batch, trạng thái Dropout, RNG và checkpoint cũ không có trong file Word.
3. Mã dựng lại giữ ID lớp 1–16; mã công bố năm 2021 sắp lớp theo tần suất trước khi huấn luyện.
4. Smoke test xác minh code chạy và gradient đi qua mạng, không chứng minh các bảng kết quả cuối cùng sẽ trùng.

## Điều kiện tối thiểu để nộp an toàn

- Có tuyên bố trung thực đây là source phục hồi nếu không tìm được file gốc.
- Chạy ít nhất một full run end-to-end và lưu log, config, checkpoint, metrics.
- Chạy đủ ba seed nếu source được mô tả là source tái lập kết quả trong luận văn.
- Đính kèm dữ liệu hoặc hướng dẫn lấy đúng ba file `.mat`.
- Nếu trường yêu cầu một gói duy nhất, đính kèm đường dẫn hoặc hướng dẫn chạy project demo riêng.
- Đối chiếu số liệu mới với luận văn; giải thích mọi sai khác, không thay số trong luận văn bằng kết quả chưa kiểm chứng.

