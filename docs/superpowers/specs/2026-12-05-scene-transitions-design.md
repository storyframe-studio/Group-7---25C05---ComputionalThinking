# Chuyển cảnh liền mạch (ANIMATION)

## Mục đích
Video đang giống các slide rời nhau. Muốn người xem thấy một màn diễn liên tục: người que ở lại sân khấu và dẫn sang ý tiếp theo.

## Phạm vi
- Một ô bật/tắt mới "Connected scenes", mặc định tắt; truyền như `parallax`. Tắt thì video như hiện tại.
- Không đổi: độ dài video, giọng đọc, phụ đề, infographic, `ai_animation.py`.
- Không làm: đi lại ngẫu nhiên, lật nền kiểu trang sách, người que đẩy/kéo vật.

## Cách làm đã cân nhắc
| Cách | Được / mất |
|---|---|
| **Chuyển động nằm trong thời lượng của cảnh (chọn)** | Không lệch giọng đọc; mỗi cảnh phải biết cảnh trước và sau. |
| Chèn đoạn chuyển riêng giữa hai cảnh | Dễ viết hơn nhưng video dài thêm, lệch timeline và phụ đề. |
| Chỉ đổi hiệu ứng trong `render.py` | Rẻ nhất nhưng vật và người que không ra vào được. |

## "Cùng nền" (bạn chọn A)
Cùng địa điểm của storyboard, hoặc cả video khi AI không chia địa điểm. Các cảnh liền nhau cùng nền tạo thành một **nhóm**.

## Giai đoạn 1: liền mạch
1. **Nền cố định trong nhóm:** nhà, đồi, sao, màu nền lấy theo cảnh đầu nhóm. Header vẫn đổi theo từng cảnh.
2. **Người que giữ một bên** trong cả nhóm; chỉ đi từ ngoài vào ở cảnh đầu video.
3. **Camera về toàn cảnh** trong 0,4 s cuối mỗi cảnh và bắt đầu cảnh sau từ toàn cảnh, để không bị giật.
4. **Cùng nhóm:** 0,4 s cuối, vật cũ trượt ra và mờ dần; vật mới vào theo lời đọc như hiện nay. Vật có ở cả hai cảnh thì ở lại và trượt sang chỗ mới.
5. **Khác nhóm:** 0,8 s đầu cảnh mới, sân khấu cũ lia ra, sân khấu mới lia vào (cả người que trong đó). Header và phụ đề đứng yên.

## Giai đoạn 2: biểu cảm (làm sau khi bạn xem giai đoạn 1)
1. Người que quay đầu theo vật đang rời đi hoặc đi vào. Không quay người ra sau: mặt luôn hướng về vật, lùi ra thì đi lùi chậm.
2. Mỗi cảnh tối đa một lần bước vài bước về phía vật đang được nhắc, rồi về chỗ cũ trước khi hết cảnh. Không bước nếu cảnh quá ngắn hoặc sẽ đè lên vật.
3. Cảnh xa trôi chậm hơn khi lia (khi bật parallax).

## Kiểm chứng
- Tắt: khung hình giống hệt hiện tại.
- Bật: hai khung hai bên điểm nối cùng nhóm có nền trùng nhau; số khung và độ dài không đổi.
- `check_animation` không báo lấn dải phụ đề; chạy cùng parallax và Fast cuts.
- Render một đoạn ngắn để bạn xem; đo thời gian render.

## Số đo
0,4 s và 0,8 s là giả định ban đầu, chỉnh sau khi xem video.
