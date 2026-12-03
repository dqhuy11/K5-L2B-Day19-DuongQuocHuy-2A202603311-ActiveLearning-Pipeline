# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho mọi vòng. Cấu hình mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh, 101 box: `car` 86, `truck` 5, `pedestrian` 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng nguyên gợi ý của `al.py init --seed 42`, không đổi ảnh nào. Danh sách trải đều các đoạn ghi và các ảnh cách nhau đủ xa về thời gian, nên vòng 0 phủ được nhiều bối cảnh (ngã tư, đường thẳng, bãi đỗ) thay vì tập trung vào một đoạn. 20 ảnh có 44 box: `car` 31, `truck` 7, `pedestrian` 6.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài [GUIDELINE](docs/GUIDELINE.md). Áp chặt ngưỡng 16 px: lần import test đầu tiên bị từ chối vì 45 box thấp hơn 16 px (ví dụ `d19_042`, `d19_123`, `d19_168`), tôi đã xóa các box này. Ở vòng 2, tôi xóa 3 box gợi ý dưới ngưỡng trong `d19_138`, `d19_164`, `d19_172`. Xe bán tải (pickup) thùng thấp gán `car` theo hướng dẫn.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.652 | 0.796 | 0.772 | 0.784 | 0.872 | 0.305 | 0.780 |
| round0 | 20 | 0.744 | 0.856 | 0.762 | 0.806 | 0.905 | 0.546 | 0.782 |
| round1 | 35 | 0.648 | 0.827 | 0.802 | 0.814 | 0.872 | 0.229 | 0.844 |
| round2 | 50 | 0.640 | 0.752 | 0.812 | 0.781 | 0.874 | 0.289 | 0.755 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 / 2 / 3 / 11 / 5 | `d19_191` (uncertainty 0.96, 6 box): giữa đường là một xe tiện ích kiểu off-road, không giống hẳn `car` hay `truck`. Phía xa có xe tải hộp màu trắng và dãy xe đỗ nhỏ gần ngưỡng 16 px. `d19_097` (0.90) cũng là cảnh nhiều xe nhỏ ở xa. |
| round2 | 15 / 15 | 22 / 12 / 1 / 18 / 4 | `d19_172` (uncertainty 0.86, 10 box): nhiều xe xa sát ngưỡng 16 px, một xe bán tải hoặc xe tải nhẹ ở bãi bên phải, và một người đứng cạnh cột đèn. Model vừa không chắc vật có đủ lớn không, vừa phân vân giữa `car` và `truck`. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2, 50 ảnh) có mAP50 0.640, thấp hơn baseline 0.652 một chút. Kết quả tốt nhất là round0 (0.744). So với baseline: `car` 0.872 → 0.874 (gần như không đổi), `truck` 0.305 → 0.289, `pedestrian` 0.780 → 0.755. Recall tăng từ 0.772 lên 0.812, nhưng precision giảm từ 0.796 xuống 0.752. Model bắt được nhiều vật hơn, đổi lại nhận nhầm nhiều hơn: FP của `truck` tăng từ 11 lên 17.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Cải thiện nhiều nhất là `truck` ở round0 (0.305 → 0.546), nhưng không giữ được: lớp này rơi xuống 0.229 ở round1 và 0.289 ở round2. `pedestrian` tốt nhất ở round1 (0.844, bắt được 8/10). `truck` là lớp kém nhất và dao động mạnh nhất, vì hai lý do. (1) Test chỉ có 5 truck, nên một box đúng hay sai làm recall thay đổi 20%. (2) Quy ước "pickup → `car`" của hướng dẫn mâu thuẫn với COCO, nơi pickup thường được tính là truck. Các vòng sau thêm nhiều nhãn `truck` (7 → 12 → 10), làm model càng nghiêng về `truck` với xe cỡ lớn ở gần.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) **Bỏ sót:** `d19_184`, chiếc bán tải ở gần (box `car` cao 72 px) bị model round2 dự đoán là `truck` với độ tin cậy 0.94. Lỗi này tính đồng thời là FN của `car` và FP của `truck`. Giả thuyết: weight COCO gắn pickup với truck, và tập train có quá ít pickup gán `car` để sửa lại. Cùng kiểu lỗi xuất hiện ở `d19_037`, `d19_070`, `d19_084`, `d19_272`, `d19_280`, chiếm phần lớn trong 15 FN của `car`. **Nhận nhầm:** `d19_068`, model dự đoán `car` (0.88) ở vùng [222, 155, 240, 171], cao khoảng 16 px, mà test không có nhãn. Giả thuyết: đây là xe ở xa nằm sát ngưỡng 16 px mà tôi đã bỏ khi gán test, nên model không sai về hình ảnh mà lệch về quy ước kích thước.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều các đoạn ghi và khá thưa: 44 box cho 20 ảnh (2.2 box/ảnh). Model chọn cảnh đông và khó hơn: round1 có 80 box cho 15 ảnh (5.3 box/ảnh), round2 có 53 box (3.5 box/ảnh). Các ảnh này nhiều xe nhỏ sát ngưỡng, nhiều xe khó phân loại `car`/`truck` và ít người đi bộ (chỉ 4 rồi 3). Nhãn gợi ý ở round2 cần sửa nhiều hơn round1 (thêm 18 so với 11, chỉnh 12 so với 2), cho thấy model chủ động tìm đúng chỗ nó yếu. Tuy vậy, việc dồn thêm ảnh nhiều truck và ít pedestrian không làm mAP trên test tăng.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ và các khung hình trong cùng đoạn ghi giống nhau, nên các số đo không độc lập. Với chỉ 5 truck và 10 pedestrian, AP50 của hai lớp này thay đổi rất mạnh chỉ vì một box. Chênh lệch nhỏ như round1 0.648 so với round2 0.640 không đủ để kết luận vòng nào tốt hơn. Mỗi vòng train lại từ weight COCO và chỉ chạy một lần, nên tôi không tách được phần thay đổi do dữ liệu mới với phần do ngẫu nhiên khi train.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng sau round2 vì hết thời gian của buổi lab (danh sách `selections/round3.txt` đã có sẵn). Nếu có thêm hai giờ, tôi sẽ: (1) làm round3; (2) bổ sung có chủ đích các ảnh có pickup gán `car` để xử lý lỗi nhầm `car`/`truck`; (3) train lại mỗi vòng với 2–3 seed để ước lượng độ dao động trước khi so sánh các vòng.
