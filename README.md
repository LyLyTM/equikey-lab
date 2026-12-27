# equikey-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **keypose
equivariant SE(3) mua được gì so với ghi nhớ toạ độ tuyệt đối /
augmentation, và nó vỡ ở đâu: đối xứng vật, pose ước lượng nhiễu,
scale/phản xạ ngoài SE(3)** — lấy cảm hứng từ paper *EquiKey:
Object-Centric SE(3)-Equivariant Keypose Guidance for One-Shot VLA
Adaptation* (Zhian Su và cộng sự, arXiv:2612.40587, nộp 24/12/2026,
https://arxiv.org/abs/2612.40587).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập hệ EquiKey/EquiKey-VLA (predictor học được, VLA đóng
> băng, RoboTwin 2.0) hay số 77,1%/76,9% Easy/Hard, 73,3% thật so
> 18,3% baseline của tác giả. Lab tự hình thức hoá câu hỏi ở quy mô
> nhỏ nhất giải được exact: **một demonstration cho 4 keypose trong hệ
> vật; vật dời tới pose (R, t) bất kỳ thì từng kiểu predictor đúng
> bao nhiêu, và thành phần nào của pipeline (equivariance, pose ước
> lượng, lịch keypose thưa, re-grounding) đóng góp gì?**

## Mô hình

- 4 keypose demo trong hệ vật: `(2,0,1), (2,1,1), (0,1,2), (-1,0,2)`
  (approach/grasp/lift/place). Thành công: sai số bình phương mỗi
  keypose `<= 1/4`.
- Census pose: 24 phép quay khối lập phương (ma trận hoán vị có dấu
  det +1) × tịnh tiến nguyên `[-2,2]^3` = 3.000 pose.
- Predictor: `absolute` (ghi nhớ toạ độ thế giới của demo),
  `translation_only` (theo tịnh tiến, mù quay), `rotation_only` (theo
  quay, mù tịnh tiến), `equivariant` (biến đổi keypose tương đối đúng
  `Rk + t`), `estimated_pose` (dạng equivariant nhưng pose ước lượng
  lượng tử hoá/nhiễu/mơ hồ đối xứng).
- Ngoài SE(3): vật scale `s`, phản xạ gương (det −1), quay hữu tỉ
  ngoài lưới khối lập phương bị snap về phép quay gần nhất.
- Lịch keypose thưa: dense follower greedy trên lưới 2D có tường chắn
  một khe, đối chiếu BFS tối ưu; tích lũy lỗi open-loop (nối dự đoán)
  vs re-grounded (neo lại hệ vật mỗi keypose), liệt kê exact mọi mẫu
  dấu lỗi.

## Phát hiện chính (exact)

- **Equivariance là toàn bộ trò chơi ở census pose:** equivariant
  3.000/3.000 (100%, sai số 0); absolute **1/3.000** (chỉ đúng pose
  demo, sai số TB 16,5); translation-only 1/24 (chỉ khi không quay);
  rotation-only 1/125 (chỉ khi không tịnh tiến). Mỗi thành phần pose
  bị mù là mất đúng thừa số của thành phần đó.
- **Mù quay tệ dần theo góc:** translation-only sai số TB 0 (0°) →
  7 (90°) → 10,5 (120°) → 14 (180°), thành công 0% ở mọi lớp góc khác
  0. Rotation-only: `|t|^2 = 0` thành công 100%, mọi vỏ `|t|^2 >= 1`
  thành công **0%** — dung sai 1/2 không nuốt nổi một bước tịnh tiến
  nguyên.
- **Augmentation không thay được equivariance ở dung sai chặt:** phép
  quay khối lập phương khác gần nhất cách nhau sai số TB `11/2` — gấp
  22 lần dung sai 1/4. Bộ nhớ `k` phép quay augment phủ đúng `k/24`
  (kiểm chứng exhaustive k=1..4): không phép quay nào che hộ phép quay
  khác. Dung sai phải nới tới `err2 <= 7` (28 lần) một phép quay ghi
  nhớ mới phủ được 7/24. Muốn phủ 24 phép quay bằng ghi nhớ cần 24
  demo/augment; equivariance cần 1.
- **Đối xứng vật là lỗ hổng của chính equivariance:** pose chỉ biết
  tới nhóm đối xứng H thì predictor equivariant phát `R·h·k` thay vì
  `R·k`, thành công đúng `1/|H|`: gạch 3×2×1 (|H|=4) 25%, lăng trụ
  vuông 2×2×1 (|H|=8) 12,5%, khối lập phương (|H|=24) 4,17% — sai số
  TB 10,5 cả ba. Keypose nằm trên trục đối xứng an toàn hơn hẳn
  (50%/50%/16,7%): **vị trí keypose quyết định độ phơi nhiễm đối
  xứng**, không phải kiến trúc.
- **Pose ước lượng lượng tử hoá:** snap tịnh tiến về lưới nguyên (quay
  biết exact) trên lưới 1/4 trong `[-1,1]^3`: thành công 397/729 =
  54,46%, sai số TB đúng `1/4` — nằm ngay biên dung sai. Nhiễu tịnh
  tiến một trục: `delta <= 1/2` còn qua, `3/4` trượt.
- **Snap phép quay:** quay hữu tỉ quanh z bị snap về identity/90°;
  thành công chỉ khi góc đủ gần lưới (cos=60/61 qua, cos=12/13 trượt
  sai số 0,4231, cos=4/5 và 3/5 trượt đối xứng 1,1). Equivariance trên
  nhóm rời rạc không tự mở rộng ra SO(3) liên tục.
- **Ngoài SE(3) equivariance hết bảo hành:** scale vật `s` chỉ qua
  trong cửa sổ `[7/8, 9/8]` (sai số đối xứng quanh 1: 3/4 và 5/4 cùng
  0,3281); phản xạ gương không phép quay nào cứu được (sai số TB tốt
  nhất 2, thể tích có dấu của tứ diện keypose lật −1 → +1 — tính
  chiral là rào cứng, không phải nhiễu).
- **Keypose thưa qua khe tường biến greedy thành tối ưu:** tường chắn
  9 khe vị trí, dense follower greedy đi thẳng tới đích kẹt sau 1 bước
  ở 8/9 vị trí khe; chèn một keypose tại khe thì greedy tới đích ở
  9/9 và số bước **bằng đúng BFS tối ưu** mọi vị trí — giá trị của
  lịch keypose thưa nằm ở điểm trung gian đúng chỗ, không ở mật độ.
- **Re-grounding chặn tích lũy lỗi:** lỗi ±1/4 mỗi keypose, open-loop
  nối dự đoán: thành công 100% (K=1,2) → 87,5% (K=4) → 71,09% (K=8),
  E[err2] = K/16 tăng tuyến tính, max K/4. Neo lại hệ vật mỗi keypose:
  thành công 100%, E[err2] = 1/16, max 1/4 **không đổi theo K** —
  equivariance theo vật tự nó là cơ chế reset lỗi.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test
python3 -m benchmarks.run               # 10 bảng exact, ~9 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational toy model of SE(3)-equivariant keypose guidance from one
demonstration: census over the 24 cube rotations × 125 translations.
The equivariant predictor is perfect (3000/3000); absolute memorisation
hits 1/3000, translation-only 1/24, rotation-only 1/125. Augmentation
cannot substitute for equivariance at tight tolerance — memorising k
rotations covers exactly k/24, since the nearest distinct rotation sits
at mean squared error 11/2 vs tolerance 1/4. Equivariance itself breaks
under object symmetry (success exactly 1/|H| for symmetry group H,
safer for on-axis keyposes), quantised pose estimates (54.46% success,
mean error exactly at the tolerance boundary), rotation snapping,
object scaling outside [7/8, 9/8], and reflection (chirality is a hard
barrier). One sparse keypose placed in a wall gap makes a greedy dense
follower BFS-optimal at every gap position, and re-grounding each
keypose to the object frame keeps error constant in sequence length
while open-loop chaining decays (71.09% at K=8).
