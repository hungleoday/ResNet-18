# Báo cáo thí nghiệm: Animals-10 · phân loại một nhãn

## Tóm tắt

Thí nghiệm phân loại mỗi ảnh vào đúng một trong 10 lớp: butterfly, cat, chicken, cow, dog, elephant, horse, sheep, spider, squirrel. So sánh hai phân phối train (balanced/unbalanced) và hai chiến lược ResNet-18 (head-only/fine-tune). Validation 100 ảnh và holdout test 25,429 ảnh được dùng chung giữa hai phân phối train; checkpoint được chọn theo cross-entropy validation thấp nhất.

## Cách chia dữ liệu

`raw-img` có 26,179 ảnh. Với mỗi lớp, dùng seed 42 để trộn danh sách: 10 ảnh đầu vào validation, 65 ảnh kế tiếp vào train pool, toàn bộ ảnh còn lại vào holdout test. Do đó validation có 10 ảnh/lớp, train pool có 65 ảnh/lớp, holdout test có 25,429 ảnh. Train pool còn dư 350 ảnh trong từng case; phần dư không đưa vào test.

| Lớp | Train balanced | Train unbalanced | Validation | Holdout test |
|:---|---:|---:|---:|---:|
| butterfly | 30 | 21 | 10 | 2037 |
| cat | 30 | 10 | 10 | 1593 |
| chicken | 30 | 31 | 10 | 3023 |
| cow | 30 | 55 | 10 | 1791 |
| dog | 30 | 65 | 10 | 4788 |
| elephant | 30 | 15 | 10 | 1371 |
| horse | 30 | 26 | 10 | 2548 |
| sheep | 30 | 10 | 10 | 1745 |
| spider | 30 | 48 | 10 | 4746 |
| squirrel | 30 | 19 | 10 | 1787 |

Quota unbalanced theo sơ đồ: dog=65, cow=55, cat=10, sheep=10; 160 ảnh còn lại chia theo tỉ trọng số ảnh gốc giữa sáu lớp còn lại bằng largest-remainder. Vector train thực tế được liệt kê ở trên và trong `split_summary.json`.

Các folder trong `animals10_splits` chứa file hard link tới `raw-img`, nên raw gốc không bị di chuyển và không tạo bản sao ảnh đầy đủ trên đĩa. Folder tổ chức theo `balanced_data/{train,validation,test}/<class>` và tương tự với `unbalanced_data`.

## Cấu hình huấn luyện

- Backbone: Torchvision ResNet-18, pretrained ImageNet-1K V1; thay FC thành 10 logits.
- Input 224×224; loss `CrossEntropyLoss`; optimizer AdamW.
- Head-only: đóng băng backbone, học FC với LR 1e-3.
- Fine-tune: backbone LR 1e-5, FC LR 1e-3; BatchNorm running statistics được giữ cố định.
- Batch size 16; tối đa 20 epoch; early-stopping patience 5.
- Thiết bị: cpu. Checkpoint tốt nhất là epoch có validation cross-entropy thấp nhất.
- Không dùng class weighting hay weighted sampler; phân phối train là biến số được so sánh.

## Metric

- **Accuracy (top-1):** số ảnh dự đoán đúng / tổng số ảnh.
- **Macro precision, macro recall, macro F1:** tính từng metric theo lớp rồi lấy trung bình đều 10 lớp.
- **Weighted F1:** trung bình F1 theo số ảnh thật của từng lớp.
- **Per-class accuracy:** one-vs-rest accuracy `(TP+TN)/N`; bảng cũng có precision/recall/F1 và support cho từng lớp.
- **Confusion matrix:** 10×10; hàng là nhãn thật, cột là nhãn dự đoán.

## Bảng so sánh tổng hợp

| Train distribution | Strategy | Evaluation set | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Cross-entropy |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| Balanced | head-only | Validation (100) | 0.9400 | 0.9445 | 0.9400 | 0.9403 | 0.9403 | 0.1917 |
| Balanced | head-only | Test (25,429) | 0.9312 | 0.9187 | 0.9328 | 0.9252 | 0.9314 | 0.2501 |
| Balanced | finetune | Validation (100) | 0.9400 | 0.9470 | 0.9400 | 0.9402 | 0.9402 | 0.2258 |
| Balanced | finetune | Test (25,429) | 0.9151 | 0.8994 | 0.9122 | 0.9040 | 0.9155 | 0.2674 |
| Unbalanced | head-only | Validation (100) | 0.9400 | 0.9467 | 0.9400 | 0.9402 | 0.9402 | 0.2555 |
| Unbalanced | head-only | Test (25,429) | 0.9238 | 0.9291 | 0.9065 | 0.9126 | 0.9241 | 0.2611 |
| Unbalanced | finetune | Validation (100) | 0.9400 | 0.9465 | 0.9400 | 0.9384 | 0.9384 | 0.2395 |
| Unbalanced | finetune | Test (25,429) | 0.9123 | 0.9051 | 0.8932 | 0.8968 | 0.9109 | 0.2756 |

## Checkpoint được chọn

| Distribution | Strategy | Best epoch | Lowest validation loss | Val accuracy | Val Macro-F1 | Test accuracy | Test Macro-F1 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Balanced | head-only | 20 | 0.1917 | 0.9400 | 0.9403 | 0.9312 | 0.9252 |
| Balanced | finetune | 5 | 0.2258 | 0.9400 | 0.9402 | 0.9151 | 0.9040 |
| Unbalanced | head-only | 20 | 0.2555 | 0.9400 | 0.9402 | 0.9238 | 0.9126 |
| Unbalanced | finetune | 6 | 0.2395 | 0.9400 | 0.9384 | 0.9123 | 0.8968 |

## Kết quả theo lớp trên holdout test

| Distribution | Strategy | Class | OVR accuracy | Precision | Recall | F1 | Support | TN | FP | FN | TP |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced | head-only | butterfly | 0.9917 | 0.9351 | 0.9627 | 0.9487 | 2037 | 23256 | 136 | 76 | 1961 |
| Balanced | head-only | cat | 0.9918 | 0.9164 | 0.9567 | 0.9361 | 1593 | 23697 | 139 | 69 | 1524 |
| Balanced | head-only | chicken | 0.9927 | 0.9730 | 0.9656 | 0.9693 | 3023 | 22325 | 81 | 104 | 2919 |
| Balanced | head-only | cow | 0.9785 | 0.8608 | 0.8286 | 0.8444 | 1791 | 23398 | 240 | 307 | 1484 |
| Balanced | head-only | dog | 0.9717 | 0.9569 | 0.8897 | 0.9221 | 4788 | 20449 | 192 | 528 | 4260 |
| Balanced | head-only | elephant | 0.9935 | 0.9113 | 0.9737 | 0.9415 | 1371 | 23928 | 130 | 36 | 1335 |
| Balanced | head-only | horse | 0.9764 | 0.8669 | 0.9027 | 0.8844 | 2548 | 22528 | 353 | 248 | 2300 |
| Balanced | head-only | sheep | 0.9820 | 0.8326 | 0.9232 | 0.8755 | 1745 | 23360 | 324 | 134 | 1611 |
| Balanced | head-only | spider | 0.9905 | 0.9872 | 0.9614 | 0.9742 | 4746 | 20624 | 59 | 183 | 4563 |
| Balanced | head-only | squirrel | 0.9937 | 0.9472 | 0.9636 | 0.9553 | 1787 | 23546 | 96 | 65 | 1722 |
| Balanced | finetune | butterfly | 0.9913 | 0.9382 | 0.9543 | 0.9462 | 2037 | 23264 | 128 | 93 | 1944 |
| Balanced | finetune | cat | 0.9910 | 0.9377 | 0.9171 | 0.9273 | 1593 | 23739 | 97 | 132 | 1461 |
| Balanced | finetune | chicken | 0.9907 | 0.9619 | 0.9600 | 0.9609 | 3023 | 22291 | 115 | 121 | 2902 |
| Balanced | finetune | cow | 0.9719 | 0.8481 | 0.7326 | 0.7861 | 1791 | 23403 | 235 | 479 | 1312 |
| Balanced | finetune | dog | 0.9702 | 0.9634 | 0.8751 | 0.9172 | 4788 | 20482 | 159 | 598 | 4190 |
| Balanced | finetune | elephant | 0.9893 | 0.8633 | 0.9533 | 0.9061 | 1371 | 23851 | 207 | 64 | 1307 |
| Balanced | finetune | horse | 0.9709 | 0.8282 | 0.8948 | 0.8602 | 2548 | 22408 | 473 | 268 | 2280 |
| Balanced | finetune | sheep | 0.9737 | 0.7555 | 0.9117 | 0.8263 | 1745 | 23169 | 515 | 154 | 1591 |
| Balanced | finetune | spider | 0.9904 | 0.9862 | 0.9621 | 0.9740 | 4746 | 20619 | 64 | 180 | 4566 |
| Balanced | finetune | squirrel | 0.9907 | 0.9118 | 0.9608 | 0.9357 | 1787 | 23476 | 166 | 70 | 1717 |
| Unbalanced | head-only | butterfly | 0.9927 | 0.9667 | 0.9416 | 0.9540 | 2037 | 23326 | 66 | 119 | 1918 |
| Unbalanced | head-only | cat | 0.9910 | 0.9776 | 0.8770 | 0.9246 | 1593 | 23804 | 32 | 196 | 1397 |
| Unbalanced | head-only | chicken | 0.9906 | 0.9603 | 0.9610 | 0.9606 | 3023 | 22286 | 120 | 118 | 2905 |
| Unbalanced | head-only | cow | 0.9651 | 0.6850 | 0.9336 | 0.7902 | 1791 | 22869 | 769 | 119 | 1672 |
| Unbalanced | head-only | dog | 0.9730 | 0.8986 | 0.9657 | 0.9309 | 4788 | 20119 | 522 | 164 | 4624 |
| Unbalanced | head-only | elephant | 0.9953 | 0.9868 | 0.9256 | 0.9552 | 1371 | 24041 | 17 | 102 | 1269 |
| Unbalanced | head-only | horse | 0.9800 | 0.9246 | 0.8717 | 0.8974 | 2548 | 22700 | 181 | 327 | 2221 |
| Unbalanced | head-only | sheep | 0.9751 | 0.9618 | 0.6642 | 0.7858 | 1745 | 23638 | 46 | 586 | 1159 |
| Unbalanced | head-only | spider | 0.9919 | 0.9803 | 0.9760 | 0.9781 | 4746 | 20590 | 93 | 114 | 4632 |
| Unbalanced | head-only | squirrel | 0.9928 | 0.9490 | 0.9485 | 0.9488 | 1787 | 23551 | 91 | 92 | 1695 |
| Unbalanced | finetune | butterfly | 0.9911 | 0.9585 | 0.9288 | 0.9434 | 2037 | 23310 | 82 | 145 | 1892 |
| Unbalanced | finetune | cat | 0.9896 | 0.9340 | 0.8977 | 0.9155 | 1593 | 23735 | 101 | 163 | 1430 |
| Unbalanced | finetune | chicken | 0.9893 | 0.9535 | 0.9563 | 0.9549 | 3023 | 22265 | 141 | 132 | 2891 |
| Unbalanced | finetune | cow | 0.9701 | 0.7637 | 0.8336 | 0.7971 | 1791 | 23176 | 462 | 298 | 1493 |
| Unbalanced | finetune | dog | 0.9710 | 0.9029 | 0.9480 | 0.9249 | 4788 | 20153 | 488 | 249 | 4539 |
| Unbalanced | finetune | elephant | 0.9905 | 0.8957 | 0.9329 | 0.9139 | 1371 | 23909 | 149 | 92 | 1279 |
| Unbalanced | finetune | horse | 0.9747 | 0.8861 | 0.8579 | 0.8718 | 2548 | 22600 | 281 | 362 | 2186 |
| Unbalanced | finetune | sheep | 0.9704 | 0.8924 | 0.6464 | 0.7498 | 1745 | 23548 | 136 | 617 | 1128 |
| Unbalanced | finetune | spider | 0.9884 | 0.9552 | 0.9842 | 0.9695 | 4746 | 20464 | 219 | 75 | 4671 |
| Unbalanced | finetune | squirrel | 0.9895 | 0.9087 | 0.9463 | 0.9271 | 1787 | 23472 | 170 | 96 | 1691 |

## Đồ thị và confusion matrix

![Balanced loss, accuracy and Macro-F1](training_curves_balanced.png)

![Unbalanced loss, accuracy and Macro-F1](training_curves_unbalanced.png)

![Balanced validation confusion](confusion_matrix_balanced_validation.png)

![Balanced test confusion](confusion_matrix_balanced_test.png)

![Unbalanced validation confusion](confusion_matrix_unbalanced_validation.png)

![Unbalanced test confusion](confusion_matrix_unbalanced_test.png)

![Per-class test F1 comparison](per_class_f1_test.png)

## Kết luận

- Trên tập **balanced**, head-only có test Macro-F1 cao hơn (0.9252 so với 0.9040).
- Trên tập **unbalanced**, head-only có test Macro-F1 cao hơn (0.9126 so với 0.8968).
- Macro-F1 tốt nhất trong case balanced là 0.9252; trong case unbalanced là 0.9126; chênh lệch balanced − unbalanced = 0.0126.
- Đây là kết quả của một seed/split và checkpoint chọn theo validation loss. Validation chỉ 100 ảnh; nên lặp nhiều seed trước khi khẳng định xu hướng.

## Xem ảnh dự đoán và lỗi

- [Validation predictions · balanced](validation_predictions_balanced.html)
- [Validation predictions · unbalanced](validation_predictions_unbalanced.html)
- [Test error gallery · balanced](test_error_gallery_balanced.html)
- [Test error gallery · unbalanced](test_error_gallery_unbalanced.html)

Gallery test chọn tối đa ba lỗi confidence cao và một ví dụ đúng cho mỗi lớp/mô hình. Ghi chú lỗi là heuristic dựa trên xác suất và dự đoán lớp; đây không phải giải thích nhân quả của mô hình. Hãy kiểm tra ảnh và nhãn gốc trước khi kết luận tại sao ảnh bị phân loại sai.

## Files

- `comparison.csv`: 8 dòng so sánh 2 phân phối × 2 cách train × 2 tập đánh giá.
- `per_class_metrics.csv`: Accuracy one-vs-rest, precision, recall, F1, support và TN/FP/FN/TP mỗi lớp.
- `predictions_balanced_validation.csv`, `predictions_balanced_test.csv` và file tương ứng cho unbalanced: kết quả dự đoán từng ảnh.
- `split_manifest.csv`, `split_summary.json`: kiểm toán split và số lượng theo lớp.
- `balanced/` và `unbalanced/`: lịch sử epoch, checkpoint tốt nhất của mỗi cách train.
- `REPORT.md`: báo cáo này; `README.md`: hướng dẫn chạy.

## Hạn chế

Hai test/validation giống hệt nhau giữa balanced và unbalanced để so sánh công bằng. Tuy vậy, ảnh test giữ phân phối gốc của Animals-10, còn train pool chỉ 65 ảnh/lớp. Kết quả trên một lần chia chưa đại diện cho mọi lần khởi tạo. Accuracy có thể bị chi phối bởi lớp lớn trong test, nên cần đọc cùng Macro-F1 và per-class table.
