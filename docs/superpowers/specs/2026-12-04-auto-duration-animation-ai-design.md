# Thiết kế: duration tự động và AI tự động cho Animation

Ngày 2026-12-04 · dựa trên commit d156240

## Mục tiêu
User ít phải chỉnh tay: độ dài video đi theo kịch bản (60-120 s); chọn Animation thì AI tự cấu hình.
Không đổi: Infographic (trừ phần duration), CLI, router, timeline assembler, cách vẽ.

## Cách làm đã cân nhắc
- A. duration = số từ / 165 wpm: sửa ít, nhưng phụ thuộc tốc độ đọc chưa đo.
- **B (đã chọn).** Đo giọng đọc thật rồi đặt duration: chính xác, sửa nhiều hơn một chút.

## Duration
1. Câu hỏi ở bước 1 có ghi độ dài (dùng `parse_intent_v3` đã có): đó là đích, kẹp 60-120 s và báo
   nếu bị kẹp. Research viết số câu theo đích này. Sai số 5 % như hiện tại.
2. Không ghi: research viết cho khoảng 90 s. Khi tạo video, sau bước "AI reads", đọc thử các claim
   cuối cùng; duration = tổng độ dài đo được, kẹp 60-120 s. Bộ lập kế hoạch dùng tốc độ đọc đo được,
   để không bỏ câu do giả định 165 wpm.
3. "AI reads" cần biết trước số cảnh: lấy từ duration ước tính theo số từ của tài liệu (hoặc đích ở mục 1).
4. Dài hơn 120 s: bộ chọn ý chính đã có. Ngắn hơn 60 s mà giảm tốc, thêm khoảng nghỉ vẫn không đủ:
   báo lỗi, gợi ý bổ sung nội dung.
5. Bước 4: bỏ slider Duration, hiện "khoảng X giây" (ước tính). Preset chỉ còn 480p / 720p / 1080p.
   Chi phí credit ở bước 4 tính theo ước tính nên có thể lệch khi tạo thật; budget không đủ thì báo như hiện tại.

## Animation
- AI reads = Auto, AI director = Auto (Gemini, Groq, Pollinations).
- AI background: Cloudflare, lỗi hoặc hết quota (kể cả thiếu key) thì Pollinations, rồi nền vẽ bằng code.
  Pollinations không key khoảng 1 ảnh / 45 s.
- Ẩn công tắc "Use AI" và ba mục trên. Ô đồng ý online vẫn bắt buộc.
- Đổi lại Infographic thì lựa chọn AI trước đó của user được giữ.

## Mình tự quyết (bạn phản đối thì đổi)
- Animation luôn bật "Topic-aware visuals" và ẩn ô này, vì AI background cần nó.
- Animation ẩn "AI picture of each claim" (chỉ dùng cho Infographic).
- Độ dài chỉ đọc từ ô câu hỏi, không đọc từ tài liệu đính kèm.

## Kiểm chứng
Test mới: đọc và kẹp độ dài; duration theo giọng đo được (engine giả, không cần mạng); thứ tự dự phòng
background; UI Animation và Infographic. Chạy lại toàn bộ test sẵn có.
Bạn tự thử: giọng Edge tiếng Việt và key Cloudflare thật.
