# GPAT Phase 3A + 3B: Tóm tắt điều hành (tiếng Việt)

**Trạng thái:** POST_TEST_EXPLORATORY_TRAIN_ONLY.
- Chỉ dùng TRAIN; không truy cập TEST/VAL.
- Không huấn luyện GPAT.
- Không thay đổi quyết định đã đóng băng nào.

**Phiên bản tài liệu v1.1 (đính chính thuật ngữ).** Bản v1.0 được giữ nguyên, không sửa; chi tiết trong `CORRECTION_NOTICE_v1.1.md`. Không con số nào thay đổi. Các đính chính:
- H1 đóng băng là *bảo toàn đối tượng đích* (danh tính và hình học), không phải giả định "artefact nằm ở tần số cao". Phase 3A/B không kiểm định giả thuyết nào trong H1–H6.
- P3.07 và P3.11 được đánh dấu DEFERRED_TO_PHASE3C.
- P3.08-REAL vẫn không được hỗ trợ, vì không có ground truth residual live/spoof thật đã được căn chỉnh (registered).
- Tỉ lệ 0.627 năng lượng không biểu diễn được chỉ áp dụng cho thư viện residual tổng hợp do thiết kế.
- Rò rỉ miền trên đặc trưng thống kê tóm tắt không tương đương với rò rỉ trong artifact encoder đã học.

**Phạm vi.**
- 14,467 khung hình TRAIN: 1,810 video, 1,250 nhóm phân bổ, từ CASIA-FASD, MSU-MFSD và SiW-Mv2.
- 861 kiểm tra toán học trên tensor tổng hợp.
- Thư viện 37 residual mẫu, thử trên 96 ảnh nền bona fide của TRAIN.

## Kết quả chính

1. **Đại số GPAT đã đóng băng là chính xác.** Đạt 861/861 kiểm tra.
   - Sai số D11: 2.98e-07.
   - Với gamma = 0, LL được giữ nguyên tuyệt đối trong float; gradient nhánh LL = 0.0.
   - Các cận được đạt đúng: L∞ = 0.2250 (= 1,5·alpha), RMSE = 0.1299.
2. **Ảnh khuôn mặt bị LL chi phối.** Năng lượng chi tiết (sau khi bỏ DC) chỉ chiếm 0.0098 (trung vị, bona fide).
3. **Khác biệt tần số giữa live và spoof nhỏ và phụ thuộc vào bộ dữ liệu cũng như kiểu tấn công.**
   - Chỉ 3/13 đặc trưng cùng dấu trên cả ba bộ dữ liệu.
   - Ở CASIA-FASD, print và replay đẩy tỉ lệ HF theo hai hướng ngược nhau: +0.28 so với -0.58.
4. **Trên các đặc trưng thống kê tóm tắt theo băng, LL chứa lượng thông tin liveness ít nhất ngang HF.**
   - AUC của probe: LL 0.763 so với HF 0.672 khi cùng số chiều.
   - Đặc trưng thống kê tóm tắt của HF nhận ra bộ dữ liệu với AUC 0.987.
   - Probe HF huấn luyện trên hai bộ còn lại bị đảo ngược trên MSU-MFSD (AUC 0.319). Đây là dấu hiệu "đường tắt miền" (domain shortcut) ở mức đặc trưng tóm tắt.
   - Đây chỉ là probe trên đặc trưng thống kê thủ công. Nó không chứng minh artifact encoder đã học của GPAT bị rò rỉ, vì encoder này chưa được huấn luyện hay probe.
5. **Trên thư viện residual tổng hợp do thiết kế, giới hạn biểu diễn chủ yếu đến từ việc khóa LL, không phải từ alpha.**
   - Residual trung bình của thư viện tổng hợp mất 0.627 năng lượng khi gamma = 0. Đây không phải ước lượng cho artefact tấn công thật.
   - alpha = 0.15 gần như không ràng buộc với residual RMS ≤ 0.10: sai số 0.649, so với 0.627 khi alpha = 1.
6. **Dải ablation gamma {0.02, 0.05, 0.10} quá hẹp để làm ablation năng lực biểu diễn.** Nó chỉ làm dịch trung bình khối 2×2 tối đa 0.32 mức 8-bit, nhỏ hơn một bước lượng tử.
7. **Bảo toàn LL không còn nguyên sau khi xuất ảnh.**
   - Clip về [-1, 1] và chuyển sang uint8 gây trôi trung bình khối tới 7.17 mức.
   - Sai số LL tương đối: 1.17%.
   - Một phép chiếu bảo toàn trung bình khối (chỉ mang tính tham chiếu khám phá) giảm mức trôi còn 0.25 mức.
8. **Haar ở level 1 là lựa chọn duy nhất (trong các lựa chọn đã thử) mà "khóa LL" đồng nghĩa với "giữ mọi trung bình khối 2×2".**
   - Hệ số trôi: Haar 0.00, các cơ sở khác 0.51–1.48, Haar level 2 0.750.
   - Haar có độ khuếch đại L∞ nhỏ nhất (1.50) và ít nhạy dịch chuyển nhất khi đo không dính đường nối (0.042).
   - Haar không có lợi thế phân biệt: 0.636 so với 0.671.

## Trạng thái thiết kế

Chỉ là bằng chứng; không cho phép bất kỳ thay đổi nào.

| Thành phần | Trạng thái |
|---|---|
| Haar, level 1 | SUPPORTED_BY_CURRENT_EVIDENCE |
| Khóa cứng LL | PARTIALLY_SUPPORTED |
| alpha ≤ 0.15 | SUPPORTED (giá trị tối đa) / PARTIALLY_SUPPORTED (đầu curriculum) |
| Dải gamma ablation | CHALLENGED_BY_CURRENT_EVIDENCE (nếu dùng làm ablation năng lực) |
| Biểu diễn high-pass | SUPPORTED (cài đặt) / INCONCLUSIVE (nội dung thông tin) |
| Đầu vào artifact encoder | REQUIRES_FURTHER_INVESTIGATION |
| Chính sách xuất ảnh | CHALLENGED_BY_CURRENT_EVIDENCE (đối với bảo toàn LL sau xuất) |

## Lưu ý quan trọng

- **Có một khiếm khuyết trong giao thức đã đóng băng: phép đo dịch chuyển vòng (circular shift).**
  - Nó bị nhiễm "đường nối" (wrap seam), khiến Haar trông như nhạy dịch chuyển nhất.
  - Đo đúng cách (crop, và phép đo post-hoc loại bỏ hệ số gần biên), Haar lại ít nhạy nhất.
  - Kết quả gốc được giữ nguyên và công bố kèm theo.
- Mọi kết luận về "đường tắt miền" chỉ nói về ba miền TRAIN và về các probe trên đặc trưng thống kê, không phải về detector.

## Bước tiếp theo đề xuất

Cần chủ nghiên cứu phê duyệt cho Phase 3C (P3.07, P3.11: DEFERRED_TO_PHASE3C):
1. probe rò rỉ miền và danh tính trên đặc trưng của artifact encoder;
2. đo độ nhạy hình học và danh tính của việc khóa LL, kể cả qua bước xuất ảnh.
