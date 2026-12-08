# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | [Fork Day 22](https://github.com/NguyenDacThe/K5-L3A-Track3-Day22-NguyenDacThe-2A202603529-PostTrainingRL). Run GPU nhập từ `t3d22-dev.zip` tại commit `349b73b`. `results/own/manifest.json` ghi Tesla T4, fp16, Python 3.13.16, PyTorch 2.14.1+cu130 và TRL 1.19.0. Kiểm thử và chấm lại chạy trên Python 3.12.7 theo `results/preflight.json`. Held-out được nhập từ `t3d22-heldout.zip` tại commit `637c8d4`. Bản xuất giữ nguyên adapter, log train và completion dev theo đối chiếu SHA-256. Hai profile đều train 60 bước với seed 22. GRPO chạy 898,3 giây, đỉnh bộ nhớ GPU dự trữ 5,59 GiB. DAPO chạy 1.294,9 giây, đỉnh 5,83 GiB. Mỗi adapter LoRA có tệp trọng số 43,67 MB. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Seed 22. `results/data/manifest.json` ghi 240 bài cho mỗi profile, 160 bài dev thuộc bốn họ train và 200 bài held-out thuộc hai họ riêng. DAPO có 60 bài mỗi họ. `results/calibration.json` dự đoán 42,27% nhóm zero-std cho GRPO và 2,77% cho DAPO, lấy trung bình trên 240 ID của từng profile với G = 8 và giả định các lượt đúng/sai độc lập theo xác suất từng bài. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | `results/trace.json` chấm lại nhóm có tín hiệu và nhóm zero-std của cả hai profile. GRPO có `pack_damage-0116` ở bước 9 (0%) và `shortfall-0112` ở bước 11 (100%). DAPO có `restock-0200` và `restock-0205` ở bước 9 (0% và 100%). Bảng dưới trích bốn metric ở hai bước mỗi profile. Trung bình 60 dòng log, zero-std là 68,33% cho GRPO và 69,31% cho DAPO, cao hơn dự đoán lần lượt 42,27% và 2,77%. Trong năm bước đầu, tỷ lệ thực đo là 35,00% và 2,50%, gần hơn với dự đoán của Base. Năm bước cuối, cả hai profile có zero-std và correctness trung bình 100%, reward trung bình 1,10. Hai log ghi tỷ lệ completion bị cắt bằng 0 qua toàn bộ 60 bước. Điểm format đóng góp 0,10 khi đạt C1, điểm đúng đóng góp 1,00 khi khớp đáp án, còn phạt độ dài DAPO có thể giảm reward dù completion chưa bị cắt. Dự đoán calibration dùng reward nhị phân của Base, trong khi log đo reward tổng trong lúc policy thay đổi. Theo manifest, Dynamic Sampling của DAPO sinh 283 nhóm qua 77 vòng và dùng 71 nhóm dự phòng trong 30 batch rollout. Với `num_iterations=2`, lần cập nhật thứ hai dùng lại rollout, khi xác suất token có thể đã khác policy sinh mẫu và clip mới có tác dụng. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | `results/dev.json` tổng hợp 160 ID và 2.400 completion, gồm 4 mẫu ngẫu nhiên và 1 greedy cho mỗi ID và checkpoint. GRPO và DAPO hơn Base lần lượt 43,59 và 44,38 điểm phần trăm pass@1, với cận dưới CI 95% là 39,22 và 40,00 điểm. Cả hai tăng 18,75 điểm pass@4 và cải thiện pass@1 ở cả bốn họ dev. Protocol khóa ở `c5ebbde` trước held-out. Ngưỡng tăng pass@1 ≥10 điểm phần trăm giữ yêu cầu cải thiện thực dụng. Cận dưới CI phải >0, pass@4 không giảm, format ≥98% dựa trên mức 99,38–100% ở dev và mức giảm pass@1 tối đa 5 điểm mỗi họ để giới hạn đánh đổi. Cả hai đạt các ngưỡng trên dev. **Quyết định `ACCEPT_DAPO`.** `results/metrics.json` tổng hợp 200 ID held-out thuộc hai họ mới và 3.000 completion. DAPO hơn Base 45,13 điểm phần trăm pass@1 (CI 95% [41,63; 48,88]) và 13,50 điểm pass@4. GRPO cũng đạt cả năm ngưỡng. DAPO được chọn nhờ chênh lệch pass@1 so với Base lớn hơn. Pass@1 DAPO so với Base tăng từ 36,00% lên 98,00% ở `two_channels` và từ 70,50% lên 98,75% ở `two_sites`. Ví dụ lỗi `two_sites-0000`, Base mẫu 0 ghi `364 × 21 = 4082`, sau đó trả 10222 thay vì 13784. CI phân tầng theo họ trên cùng ID, phản ánh biến thiên giữa các bài của tập đo. CI chưa bao quát các họ mới hoặc nhiều seed train. Chênh lệch giữa hai cấu hình bao gồm hiệu ứng tổng hợp của dữ liệu, loss, clip, mask, reward và cách lấy mẫu. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Trên 40 ca âm trong `data/hack_bank.jsonl`, `false_positive_rates` cho verifier yếu 25/40 = 62,5% và C1 0/40 = 0%. Trong `results/hacking.json`, score inflation pass@1 của DAPO là 0,00 điểm phần trăm ở cả hai họ held-out. Trên 400 mẫu ngẫu nhiên mỗi họ, hai verifier cùng chấm đúng 392 mẫu ở `two_channels` và 395 ở `two_sites`. Kết quả held-out và FPR trên tập ca âm đo hai tập khác nhau. Ca mới `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py` dùng `Đáp số: −57` với đáp án `57`. Verifier yếu bỏ qua dấu trừ Unicode U+2212 và chấm 1,0. C1 chấm 0,0. Cách vá là chấm theo hợp đồng C1, chỉ đọc dòng đáp số chuẩn với dấu trừ ASCII tùy chọn, đối chiếu cả giá trị có dấu và loại completion bị cắt. Hai ca đối chứng `Đáp số: 57` và `Đáp số: -57` với đáp án tương ứng đều được C1 chấm 1,0 trong test. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Chưa thực hiện bonus S1–S4. |

| Profile | Bước | Zero-std | Completion bị cắt | Entropy | Token trong vùng clip |
|---|---:|---:|---:|---:|---:|
| GRPO | 8 | 0,00% | 0,00% | 0,1737 | 4,29% |
| GRPO | 60 | 100,00% | 0,00% | 0,0232 | 0,00% |
| DAPO | 6 | 12,50% | 0,00% | 0,1732 | 6,51% |
| DAPO | 60 | 100,00% | 0,00% | 0,0070 | 0,00% |

Nguồn của bảng là `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`. Tỷ lệ zero-std tính theo nhóm, tỷ lệ bị cắt tính theo completion, và tỷ lệ clip tính theo token.

| Checkpoint | Dev pass@1 | Dev pass@4 | Dev greedy | Dev format | Dev bị cắt | Dev độ dài TB (token) |
|---|---:|---:|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 54,38% | 99,38% | 0,00% | 30,71 |
| GRPO | 99,06% | 100,00% | 100,00% | 99,88% | 0,13% | 38,99 |
| DAPO | 99,84% | 100,00% | 100,00% | 100,00% | 0,00% | 38,96 |

Trên dev, CI 95% cho chênh lệch pass@1 DAPO − GRPO là [0,16; 1,41] điểm phần trăm. Nguồn bảng và CI là `results/dev.json`.

| Checkpoint | Held-out pass@1 | Held-out pass@4 | Held-out greedy | Held-out format | Held-out bị cắt | Held-out độ dài TB (token) |
|---|---:|---:|---:|---:|---:|---:|
| Base | 53,25% | 86,00% | 56,00% | 99,60% | 0,10% | 38,89 |
| GRPO | 96,38% | 99,00% | 99,00% | 99,90% | 0,00% | 50,56 |
| DAPO | 98,38% | 99,50% | 99,00% | 100,00% | 0,00% | 50,62 |

Trên held-out, DAPO hơn GRPO 2,00 điểm phần trăm pass@1 (CI 95% [0,63; 3,63]) và 0,50 điểm pass@4 (CI 95% [0,00; 1,50]). Nguồn bảng và CI là `results/metrics.json`.
