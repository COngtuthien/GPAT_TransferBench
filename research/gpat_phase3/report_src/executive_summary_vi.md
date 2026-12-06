# GPAT Phase 3A + 3B: Tóm tắt điều hành (tiếng Việt)

**Trạng thái:** POST_TEST_EXPLORATORY_TRAIN_ONLY.
- Chỉ dùng TRAIN; không truy cập TEST/VAL.
- Không huấn luyện GPAT.
- Không thay đổi quyết định đã đóng băng nào.

**Phạm vi.**
- [[n_frames]] khung hình TRAIN: [[n_videos]] video, [[n_groups]] nhóm phân bổ, từ CASIA-FASD, MSU-MFSD và SiW-Mv2.
- [[n_math_checks]] kiểm tra toán học trên tensor tổng hợp.
- Thư viện [[lib_n]] residual mẫu, thử trên [[x_n_bg]] ảnh nền bona fide của TRAIN.

## Kết quả chính

1. **Đại số GPAT đã đóng băng là chính xác.** Đạt [[n_math_pass]]/[[n_math_checks]] kiểm tra.
   - Sai số D11: [[m02_d11]].
   - Với gamma = 0, LL được giữ nguyên tuyệt đối trong float; gradient nhánh LL = [[m11_llgrad_g0]].
   - Các cận được đạt đúng: L∞ = [[m09_linf_g0]] (= 1,5·alpha), RMSE = [[m09_rmse_g0]].
2. **Ảnh khuôn mặt bị LL chi phối.** Năng lượng chi tiết (sau khi bỏ DC) chỉ chiếm [[live_hf_ratio_c]] (trung vị, bona fide).
3. **Khác biệt tần số giữa live và spoof nhỏ và phụ thuộc vào bộ dữ liệu cũng như kiểu tấn công.**
   - Chỉ [[n_sign_consistent]]/[[n_pooled_features]] đặc trưng cùng dấu trên cả ba bộ dữ liệu.
   - Ở CASIA-FASD, print và replay đẩy tỉ lệ HF theo hai hướng ngược nhau: [[a_casia_print_hfc]] so với [[a_casia_replay_hfc]].
4. **LL chứa lượng thông tin liveness ít nhất ngang HF.**
   - AUC của probe: LL [[p_ll]] so với HF [[p_hf_pca]] khi cùng số chiều.
   - Đặc trưng HF nhận ra bộ dữ liệu với AUC [[id_hf]].
   - Probe HF huấn luyện trên hai bộ còn lại bị đảo ngược trên MSU-MFSD (AUC [[x_lodo_msu_hf]]). Đây là dấu hiệu "đường tắt miền" (domain shortcut).
5. **Giới hạn biểu diễn chủ yếu đến từ việc khóa LL, không phải từ alpha.**
   - Residual trung bình trong thư viện mất [[lib_ll_mean]] năng lượng khi gamma = 0.
   - alpha = 0.15 gần như không ràng buộc với residual RMS ≤ 0.10: sai số [[e_g0_a15_m10]], so với [[e_a100_m10]] khi alpha = 1.
6. **Dải ablation gamma {0.02, 0.05, 0.10} quá hẹp để làm ablation năng lực biểu diễn.** Nó chỉ làm dịch trung bình khối 2×2 tối đa [[x_native_g10_lsb]] mức 8-bit, nhỏ hơn một bước lượng tử.
7. **Bảo toàn LL không còn nguyên sau khi xuất ảnh.**
   - Clip về [-1, 1] và chuyển sang uint8 gây trôi trung bình khối tới [[x_clip_lsb]] mức.
   - Sai số LL tương đối: [[x_u8_rel]].
   - Một phép chiếu bảo toàn trung bình khối (chỉ mang tính tham chiếu khám phá) giảm mức trôi còn [[x_proj_u8_lsb]] mức.
8. **Haar ở level 1 là lựa chọn duy nhất (trong các lựa chọn đã thử) mà "khóa LL" đồng nghĩa với "giữ mọi trung bình khối 2×2".**
   - Hệ số trôi: Haar [[bm_haar]], các cơ sở khác [[bm_db4]]–[[bm_sym4]], Haar level 2 [[lv_bm_2]].
   - Haar có độ khuếch đại L∞ nhỏ nhất ([[g_haar]]) và ít nhạy dịch chuyển nhất khi đo không dính đường nối ([[sh_crop_haar]]).
   - Haar không có lợi thế phân biệt: [[bp_haar]] so với [[bp_sym4]].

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

Cần chủ nghiên cứu phê duyệt cho Phase 3C:
1. probe rò rỉ miền và danh tính trên đặc trưng của artifact encoder;
2. đo độ nhạy hình học và danh tính của việc khóa LL, kể cả qua bước xuất ảnh.
