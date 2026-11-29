# Đưa StoryFrame Studio lên Streamlit Community Cloud

Mục tiêu: app chạy trên một server, cả nhóm chỉ cần mở link. API key của Gemini và Cloudflare nằm trong mục **Secrets** của server, người dùng không thấy key và không phải cài gì.

## 1. Những gì đã có sẵn trong repo

| File | Vai trò |
|---|---|
| `requirements.txt` | Thư viện Python. Streamlit Cloud **chỉ** cài file này, nên Pillow, numpy, imageio-ffmpeg, edge-tts đã được thêm vào đây. |
| `packages.txt` | Gói hệ thống Linux: `ffmpeg` và font `fonts-dejavu-core` (có dấu tiếng Việt cho chữ vẽ trên video). |
| `app.py` | Lúc khởi động sẽ chép các Secrets vào biến môi trường, nên `modules/ai` vẫn đọc `GEMINI_API_KEY`... như khi chạy trên máy. |
| `ui/runner.py` | Biến `STORYFRAME_DEFAULT_ENGINE` để đặt giọng mặc định (trên server: `edge`). |
| `.streamlit/secrets.toml.example` | Mẫu nội dung cần dán vào mục Secrets. |
| `.gitignore` | Chặn `.streamlit/secrets.toml`: repo đang **public**, tuyệt đối không commit key. |

## 2. Deploy (khoảng 5 phút, làm một lần)

1. Vào <https://share.streamlit.io> và đăng nhập bằng GitHub (dùng tài khoản có quyền với repo `vovant-org/Group-7---25C05---ComputionalThinking`).
2. Bấm **Create app**, chọn kiểu deploy từ GitHub:
   - Repository: `vovant-org/Group-7---25C05---ComputionalThinking`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: đặt tên dễ nhớ, ví dụ `storyframe-group7`
3. Mở **Advanced settings**:
   - Python version: **3.12**
   - Secrets: dán nội dung sau, thay bằng key thật:

     ```toml
     GEMINI_API_KEY = "key-gemini-that"
     CLOUDFLARE_ACCOUNT_ID = "account-id-that"
     CLOUDFLARE_API_TOKEN = "token-that"
     STORYFRAME_DEFAULT_ENGINE = "edge"
     ```
4. Bấm **Deploy**. Lần đầu mất vài phút để cài thư viện, sau đó gửi link cho nhóm.

Đổi key về sau: vào app → **Settings → Secrets**, sửa rồi lưu. App sẽ tự khởi động lại.

Mỗi lần push lên `main`, Streamlit Cloud tự cập nhật app.

## 3. Lưu ý khi dùng

- **Giọng đọc:** trên server mặc định là *Edge neural voice*. Người dùng phải tick ô "I understand the narration text is sent to an online service" thì mới tạo video được. *System voice* không chạy trên Linux, đừng chọn.
- **Quota Cloudflare** (10.000 neurons/ngày, gói miễn phí) dùng chung cho mọi người. Nhóm khoảng 3 người dùng thì đủ, nhưng không nên đưa link ra ngoài nhóm. Có thể giới hạn người xem trong mục chia sẻ (sharing) của app.
- **Video không được lưu lâu dài:** ổ đĩa của server bị xóa khi app khởi động lại hoặc ngủ. Làm xong video thì tải về ngay.
- **App ngủ:** nếu lâu không ai mở, app sẽ ngủ. Người tiếp theo bấm nút đánh thức và chờ khoảng 1 phút.
- **Tốc độ:** server miễn phí yếu hơn laptop, render video có thể chậm hơn. Nếu bị chậm hoặc lỗi bộ nhớ, chọn chất lượng thấp hơn.

## 4. Chạy trên máy vẫn như cũ

Trên máy không cần file secrets: biến môi trường Windows vẫn được dùng. Biến đã đặt trên máy luôn được ưu tiên hơn Secrets. Nếu không đặt `STORYFRAME_DEFAULT_ENGINE`, giọng mặc định vẫn là System voice (khi có pyttsx3).
