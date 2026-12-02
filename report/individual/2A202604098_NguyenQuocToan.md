# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Quốc Toàn
- MSSV: 2A202604098
- Link repo và commit code đã chạy: https://github.com/nguyenquoctoan0310/K5-L3B-Track3-Day18-NguyenQuocToan-2A202604098-MemorySystems4Agent — commit code đã chạy: `25f0010`
- Môi trường: Windows 11, Python 3.11.0, venv chỉ cài `lab/config/requirements.txt` (offline, không API key).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py          # FROZEN OK: 39/39
.venv\Scripts\python.exe lab/tools/test_lab.py -q             # 62 passed
.venv\Scripts\python.exe lab/src/benchmark.py
```

## Thiết kế CP1–CP3

**Ba lớp memory, tách biệt rõ ràng**

| Lớp | Nơi lưu | Vòng đời | Code |
|---|---|---|---|
| Short-term (recent) | RAM, `CompactMemoryManager.state[user::thread]["messages"]` | Một thread | `memory_store.py` |
| Compact summary | RAM, cùng thread: `facts` + `notes` → `summary` | Một thread | `CompactMemoryManager._compact` |
| Persistent profile | Đĩa, `state/profiles/<slug>/User.md` | Qua mọi thread và instance | `UserProfileStore` |

- **Estimator** `estimate_tokens`: `ceil(len(text.strip()) / 4)`, chuỗi rỗng/khoảng trắng → 0. Dùng chung cho Baseline, Advanced và benchmark nên mọi con số cùng một thước đo.
- **Định dạng `User.md`**: header `# User Profile` + mỗi fact một dòng `- key: value` (key theo `PROFILE_FIELDS`). `upsert_fact` dùng `edit_text` để thay đúng dòng của field ⇒ correction ghi đè fact cũ, không nhân bản dòng. Hai field dạng danh sách (`response_style` giữ 5, `interests` giữ 3 ghi chú gần nhất) vì preference thường được nhắc nhiều lần với cách nói khác nhau.
- **Bảo vệ đường dẫn** `path_for`: chỉ giữ `[A-Za-z0-9_-]`; nếu ID bị chuẩn hoá thì thêm 8 ký tự SHA-1 của ID gốc (để `a.b` và `a_b` không dùng chung file); cuối cùng `resolve()` và kiểm tra `is_relative_to(root)`, ID rỗng → `ValueError`. Ghi/đọc bằng bytes UTF-8 để Windows không đổi `\n`→`\r\n` (`file_size` khớp nội dung).
- **Extraction** `extract_profile_updates` (theo từng câu, `split_sentences`):
  - Bỏ câu hỏi (`?`, "là gì", "ở đâu", "phải không"…) và câu yêu cầu nhắc lại ("nhắc lại giúp…", "tóm tắt ngắn…").
  - Câu điều kiện ("Nếu…") không tạo fact tên/nơi ở/nghề.
  - Địa danh (`find_known_locations`) và chức danh được phân loại **theo mệnh đề** (`_entity_status`) thành `current | old | neutral`:
    - `old`: mệnh đề có nhiễu (`họp`, `công tác`, `du lịch`, `đùa`, `ví dụ`…), phía trước có dấu hiệu cũ (`không còn`, `trước đây`, `lúc đầu`, `trước đó`…), ngay trước là `từ` (từ X sang Y), hoặc ngay sau là `chỉ là…`.
    - `neutral`: chủ ngữ là người khác (`sếp`, `đồng nghiệp`, `gia đình`…) hoặc không có chủ ngữ ngôi thứ nhất.
    - `current`: ngay trước thực thể là cue (`ở`, `sống tại`, `sang`, `về`, `nơi ở hiện tại là` / `làm`, `là`, `nghề`, `chuyển sang`).
    - Lấy giá trị `current` **cuối cùng** trong message ⇒ "giờ ở Huế chứ không còn ở Đà Nẵng" → Huế.
  - Tên: `tên (là)? <Từ Viết Hoa…>` khi đứng đầu mệnh đề/sau đại từ (không bắt "corgi tên Bơ"). Đồ uống/món ăn: "… yêu thích là X". Thú cưng: "mình nuôi X". Style: câu có chủ đề trả lời/giải thích + cue `muốn/hãy/ưu tiên/thích` → phần sau cue.
- **Compact** `CompactMemoryManager.append`: thêm message; nếu `estimate(summary) + Σ estimate(messages) > threshold` **và** số message > `keep_messages` thì nén mọi message trừ `keep_messages` cuối. Summary = `Facts:` (fact trích từ message user cũ, **kế thừa** qua mọi lần nén, correction ghi đè) + `Earlier:` (cửa sổ cuộn 6 ghi chú ≤ 90 ký tự). Vì vậy summary bị chặn trên, không phình theo độ dài thread, mà fact ổn định không mất. Counter chỉ tăng khi thực sự có message bị nén, riêng từng thread.
- **Baseline** (`agent_baseline.py`): `SessionState` theo key `user::thread`, prompt mỗi lượt = toàn bộ lịch sử thread (gồm message hiện tại một lần). Trả lời bằng cách đọc lại message user **trong chính thread đó** → nhớ cùng thread, quên ở thread mới, không tạo file.
- **Advanced** (`agent_advanced.py::_reply_offline`): extract → `apply_updates` vào `User.md` → append user vào compact → đo prompt = `User.md` + summary + recent → sinh response từ hồ sơ trên đĩa → append assistant → cộng counter. Compact memory key theo `user::thread` nên hai user trùng `thread_id` không đọc lịch sử của nhau. Response cho câu hỏi chỉ liệt kê đúng field được hỏi (`answer_from_facts`), không liệt kê cả giá trị cũ.

## Hai bảng benchmark CP4

Log: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Ngưỡng compact 600 token, giữ 4 message.

**Standard** (10 conversation · 101 lượt · 14 câu recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2638 |                     11784 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2732 |                     24460 |                      1 |                  5 |                     656 |             0 |

**Long-context stress** (1 conversation · 16 lượt · 3 câu recall)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2717 |                     22092 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2937 |                     10295 |                      1 |                  5 |                     743 |            17 |

**Định nghĩa chỉ số**

- **Recall** (`recall_points`): chuẩn hoá NFC + `casefold()` cả câu trả lời và chuỗi kỳ vọng; đủ tất cả = 1, một phần = 0.5, không có hoặc expected rỗng = 0; cột là trung bình trên các câu recall.
- **Quality 0–5** (`heuristic_quality`): `3 × tỷ lệ chuỗi kỳ vọng xuất hiện` + `1` nếu câu trả lời không rỗng và không báo "chưa có thông tin/không biết" + `1` nếu độ dài 1–120 token. Đây là heuristic offline, không đánh giá ngữ nghĩa: một câu trả lời đúng chuỗi nhưng lạc ý vẫn có thể được điểm cao.
- **Agent tokens only**: Σ `estimate(user) + estimate(response)` của mọi lượt, gồm cả lượt recall.
- **Prompt tokens processed**: Σ context thực sự dùng ở từng lượt (Baseline: toàn bộ lịch sử thread; Advanced: `User.md` + summary + recent, message hiện tại đúng một lần), gồm cả lượt recall.
- **Memory growth**: Σ (kích thước `User.md` sau − trước) của mọi user trong suite; Baseline = 0.
- **Compactions**: Σ số lần compact trên mọi training thread và recall thread.

**Giao thức và state sạch** (`run_agent_benchmark`, `run_suite`): mỗi conversation nạp vào một training thread riêng; ngay sau đó mỗi câu recall dùng một thread mới riêng (`<user>:<idx>-<id>:recall-<k>`). `expected_contains` chỉ đi vào hàm chấm, agent chỉ nhận `question`. Mỗi agent của mỗi suite chạy trong `tempfile.TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), tự xoá khi xong; hồ sơ được giữ giữa các conversation của cùng suite. Chạy benchmark hai lần: `diff` hai output **giống hệt nhau** (offline xác định, không phụ thuộc `state/` cũ).

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt 1.0 ở cả hai suite vì fact nằm trên đĩa: instance mới đọc lại `User.md` từ cùng `state_dir`. Baseline đạt 0 vì mỗi câu recall ở thread mới — đúng thiết kế đối chứng (trong cùng thread Baseline vẫn nhớ, xem test `cp2`).

**Vì sao Advanced tốn prompt hơn ở Standard (24 460 vs 11 784, +108%).** Mỗi conversation chỉ ~10 lượt ngắn, lịch sử thread không bao giờ vượt 600 token nên **0 lần compact** — Advanced không được lợi gì từ nén, nhưng vẫn phải mang `User.md` (~160 token khi đầy) vào **mọi** lượt, kể cả 115 lượt ở thread mới. Thêm vào đó, câu trả lời recall của Advanced dài hơn (liệt kê fact) nên tokens hội thoại cũng nhỉnh hơn (2 732 vs 2 638). Đây là chi phí cố định của persistent memory: đổi token lấy recall 0 → 1.

**Vì sao Advanced rẻ hơn ở Stress (10 295 vs 22 092, −53%).** Mỗi lượt stress ~150–200 token; Baseline phải xử lý lại toàn bộ lịch sử ở mỗi lượt nên prompt tăng gần bậc hai. Advanced compact 17 lần, context mỗi lượt bị chặn ở `User.md + summary (≤ 6 ghi chú + facts) + 4 message gần nhất`, nên prompt tăng tuyến tính. Điểm hoà vốn phụ thuộc độ dài thread: thread càng dài, lợi ích compact càng vượt chi phí profile.

**Memory growth.** 656 byte (Standard) / 743 byte (Stress). Hồ sơ tăng chậm vì field đơn bị ghi đè và field danh sách bị giới hạn (5 style, 3 interests) — tăng trưởng bị chặn trên theo số field, không theo số lượt. Đổi lại, các ghi chú style/interest là trích nguyên văn nên có chứa câu hơi lạc chủ đề (ví dụ "markdown vì dễ mở và dễ giải thích cho sinh viên" bị xếp vào style) — đó là chi phí thật vì được nạp vào prompt mỗi lượt.

**Rủi ro và giới hạn.**
- Profile có thể giữ **fact sai** nếu extraction hiểu nhầm (luật heuristic, chỉ nhận diện địa danh trong `KNOWN_LOCATIONS` và một tập chức danh hữu hạn); một lỗi ghi vào `User.md` sẽ bền vững qua mọi phiên.
- Summary chỉ giữ fact có cấu trúc + 6 ghi chú cắt ngắn, nên **mất chi tiết** nội dung (ví dụ các con số trong 4 tin tức stress). Test prompt-load chứng minh có giảm token, không chứng minh summary giữ đủ ý.
- Recall so khớp chuỗi: câu trả lời chứa cả fact cũ và mới vẫn có thể được điểm; vì vậy test correction của tôi kiểm tra cả các giá trị **không được** xuất hiện.
- Token là ước lượng `len/4`, không phải hoá đơn API; quality là heuristic chứ không phải đánh giá của LLM.

**Test cá nhân** (`lab/tests/student/test_agents.py`, log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 15 passed (6 bắt buộc + 5 bonus B1/B2 + 4 live B3); core [`pytest-core.txt`](../../lab/results/pytest-core.txt): 27 passed; toàn bộ `test_lab.py -q`: 62 passed):

1. `test_user_markdown_read_write_edit` — đọc file chưa có trả `""`, nội dung trên đĩa khớp `read_text`, `edit_text` chỉ thay lần đầu, chuỗi không có → `False` và file không đổi, `upsert_fact` không nhân bản dòng, hai user khác file, `../evil` không thoát root, `file_size` = số byte UTF-8.
2. `test_compact_trigger` — recent giữ đúng nội dung + thứ tự, ≥ 2 lần compact, fact ở message đầu ("Thu Hà", "Vinh") còn trong summary sau nhiều lần nén, summary < 1/3 lịch sử bị thay, thread khác không bị ảnh hưởng.
3. `test_cross_session_recall` — Baseline nhớ cùng thread, quên ở thread mới, không tạo file; Advanced **instance mới** + thread mới vẫn trả lời đúng tên, nơi ở, nghề.
4. `test_compact_reduces_prompt_load_on_long_thread` — 30 lượt dài: Advanced có compact và prompt < 1/3 Baseline, trong khi token hội thoại hai bên tương đương.
5. *(ngoài dataset)* `test_correction_and_noise_out_of_dataset` — tên/user/địa danh khác dataset: "từ Hải Phòng về Đà Lạt", "trước đây làm giáo viên, giờ làm kỹ sư phần mềm", "đi công tác ở Singapore", "Sếp em ở Hà Nội", câu hỏi chứa địa danh cũ → câu trả lời chỉ có Đà Lạt + kỹ sư phần mềm, không có 4 giá trị sai.
6. *(ngoài dataset)* `test_same_thread_id_does_not_leak_between_users` — hai user dùng trùng `thread_id` không thấy lịch sử của nhau.

**Lỗi đã tìm và sửa.** Lần chạy benchmark đầu Standard recall = 0.893: câu "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer" không cập nhật nghề vì mệnh đề sau dấu phẩy **lược chủ ngữ** ("mình"). Sửa để tìm chủ ngữ ngôi thứ nhất trong toàn bộ phần câu phía trước → recall lại tụt còn 0.857, vì "giờ ở Huế chứ không **còn** ở Đà Nẵng" bị ghi Đà Nẵng. Debug `_clause_bounds` cho thấy từ nối "còn" trong regex tách mệnh đề đã cắt "không còn" làm đôi nên mất dấu đính chính. Bỏ "còn" khỏi `_CLAUSE_SPLIT` → recall 1.0, 27/27 autograder vẫn pass, và thêm test #5 để khoá hành vi đính chính.

## Bonus và tự đánh giá

Làm cả ba: **B1**, **B2** (offline, xác định) và **B3** (live với OpenAI `gpt-4o-mini`). B1/B2 tái hiện bằng `python lab/src/benchmark.py --bonus` (log [`lab/results/bonus.txt`](../../lab/results/bonus.txt), chạy 2 lần cho output giống hệt nhau), test [`test_bonus.py`](../../lab/tests/student/test_bonus.py) (5 test). B3 xem mục riêng bên dưới.

### B1 — Confidence threshold

- `extract_scored_profile_updates` gắn confidence cho từng fact theo câu chứa nó (`sentence_confidence`): câu dè dặt / dự định (`có lẽ`, `hình như`, `có thể`, `đang cân nhắc`, `định`, `sẽ`, `tháng sau`…) → **0.4**; khẳng định mạnh / đính chính (`giờ`, `không còn`, `hiện tại`, `vẫn là`, `đính chính`) → **0.95**; bình thường → 0.8; style/interests (trích nguyên văn) → 0.75.
- `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7, biến `PROFILE_CONFIDENCE_THRESHOLD`); fact bị loại trả về trong `result["low_confidence"]`, không ghi `User.md`. `extract_profile_updates` vẫn trả `dict[str, str]` như hợp đồng.
- **Đối chứng trước/sau** (cùng kịch bản ngoài dataset, hỏi ở thread mới "Hiện tại mình đang ở đâu và làm nghề gì?"):

| Threshold | Kịch bản | Fact bị loại | Trả lời | Kết quả |
|---|---|---:|---|---|
| 0.0 | chỉ có câu dè dặt | 0 | Đà Lạt · product manager | **SAI** |
| 0.0 | dè dặt rồi xác nhận | 0 | Đà Lạt · data analyst | đúng |
| 0.7 | chỉ có câu dè dặt | 2 | Huế · data analyst | đúng |
| 0.7 | dè dặt rồi xác nhận | 1 | Đà Lạt · data analyst | đúng |

- Tác dụng: chặn "có lẽ tháng sau sẽ chuyển sang Đà Lạt" và "đang cân nhắc chuyển sang làm product manager" ghi đè fact thật, nhưng vẫn nhận đính chính khi người dùng khẳng định ("Giờ mình đã chuyển…"). Benchmark chính vẫn recall 1.0 với ngưỡng bật.
- Rủi ro: danh sách từ dè dặt là heuristic. "sẽ" trong một câu khẳng định thật (ví dụ "mình sẽ ở Huế lâu dài") bị loại nhầm → **bỏ sót fact đúng**; ngược lại câu dè dặt không có từ trong danh sách vẫn lọt qua. Ngưỡng càng cao càng ít ghi sai nhưng càng nhiều bỏ sót.

### B2 — Memory decay có kiểm soát

- `touch_facts` lưu cho mỗi field số lần được khẳng định và thời điểm gần nhất vào `User.meta.json` cạnh `User.md`. `apply_decay(store, user, DecayPolicy, now)` xoá dòng fact khi **không được nhắc lại quá `ttl_seconds` và số lần xác nhận < `min_confirmations`**; `protected_fields` (mặc định `name`) không bao giờ decay; field không có metadata không bị xoá (không đủ căn cứ).
- Agent chạy decay ở **đầu** mỗi lượt (trước khi đọc hồ sơ). Thời gian lấy từ `agent.clock` (inject được) nên test xác định. **Mặc định tắt** (`agent.decay_policy = None`) để benchmark chính không đổi.
- **Đối chứng** (TTL 30 ngày, cần ≥ 2 lần xác nhận). Ngày 0: tên + mèo Mướp + món bún bò; ngày 10 và 20 nhắc lại bún bò; ngày 45 hỏi lại:

| Decay | Đã quên | `User.md` trước → sau | Trả lời ngày 45 | Recall |
|---|---|---|---|---:|
| tắt | — | 88 → 88 B | Bảo Ngọc · bún bò · mèo tên Mướp | 1.0 |
| bật | pet | 88 → 63 B | Bảo Ngọc · bún bò · *chưa có thông tin thú cưng* | 0.5 |

- Test còn kiểm tra: trước TTL không quên gì; chạy decay lần hai không quên thêm; nhắc lại con mèo ở ngày 25 thì ngày 45 vẫn nhớ.
- Tác động và rủi ro: decay giảm kích thước hồ sơ (−28% ở ví dụ) → giảm prompt mỗi lượt và loại bỏ preference lỗi thời. Nhưng bảng trên cũng cho thấy **nguy cơ quên fact còn đúng**: con mèo vẫn tồn tại, chỉ là người dùng không nhắc lại → recall giảm 1.0 → 0.5. Vì vậy decay chỉ nên áp cho fact có tính tạm thời; với fact định danh/ít đổi nên bảo vệ (như `name`) hoặc đặt TTL dài hơn.

### B3 — Live mode (OpenAI `gpt-4o-mini`, temperature 0)

**Thiết kế.** Live chỉ bật khi `force_offline=False` **và** `config.live_mode` (có `LLM_PROVIDER` + credentials, `LAB_FORCE_OFFLINE` không bật); model tạo bằng `build_chat_model(self.config.model)` nên đổi provider chỉ cần sửa `.env`. Ba lớp memory **vẫn do agent quản lý**, model chỉ thay bước sinh câu trả lời (`AdvancedAgent._run_turn(live=True)` dùng chung luồng với offline):
- Baseline live: gửi `LIVE_SYSTEM_PROMPT` + toàn bộ lịch sử của thread hiện tại (`SessionState` đóng vai InMemorySaver) — vẫn quên ở thread mới.
- Advanced live: dynamic system prompt (`_live_system_prompt`) tiêm `User.md` + summary của thread; recent messages của `CompactMemoryManager` đi dưới dạng hội thoại. Ghi/sửa `User.md` vẫn dùng extraction + confidence threshold (xác định, không tốn thêm API call).
- Đếm token: hai cột token vẫn dùng **cùng estimator** với offline (có cộng system prompt) để so sánh được; token thật do provider báo (`usage_metadata`) được cộng riêng (`provider_token_usage`).

**Tái hiện** (môi trường riêng, không cần cho core):
```powershell
python -m venv .venv-live
.venv-live\Scripts\python.exe -m pip install -r lab/config/requirements-live.txt
# .env ở root (bị .gitignore): LAB_FORCE_OFFLINE=0, LLM_PROVIDER=openai, LLM_MODEL=gpt-4o-mini, OPENAI_API_KEY=...
.venv-live\Scripts\python.exe lab/src/benchmark.py --live
```
Log: [`lab/results/benchmark-live.txt`](../../lab/results/benchmark-live.txt) — chỉ in provider/model/temperature, đã quét không có key. Test không cần mạng: [`test_live.py`](../../lab/tests/student/test_live.py) (4 test với chat model giả) kiểm tra live tắt khi không có key/ép offline, system prompt live chứa fact từ `User.md` sau restart, Baseline live không gửi lịch sử thread khác, Advanced live chỉ gửi recent + summary sau compact.

**So sánh offline vs live** (cùng giao thức, cùng dataset):

| Suite | Agent | Recall offline → live | Quality offline → live | Prompt (estimator) offline → live | Compactions offline → live | Token thật input / output | Chi phí ước tính |
|---|---|---|---|---|---|---|---:|
| Standard | Baseline | 0 → 0 | 1 → 2 | 11 784 → 29 903 | 0 → 0 | 37 894 / 3 620 | $0.0079 |
| Standard | Advanced | 1 → 1 | 5 → 5 | 24 460 → 48 923 | 0 → 5 | 61 595 / 5 256 | $0.0124 |
| Stress | Baseline | 0 → 0 | 1 → 2 | 22 092 → 41 862 | 0 → 0 | 46 516 / 3 028 | $0.0088 |
| Stress | Advanced | 1 → 1 | 5 → 5 | 10 295 → 15 029 | 17 → 28 | 17 417 / 2 002 | $0.0038 |

Tổng một lần chạy live: ≈ 163k input + 14k output token, **≈ $0.033** (giá tham khảo $0.15 / $0.60 cho 1M token input/output của `gpt-4o-mini`; cần kiểm tra lại trang giá OpenAI).

**Nhận xét.**
- Kết luận chính **giữ nguyên khi đổi sang model thật**: Advanced recall 1.0, Baseline 0 ở cả hai suite; ở stress Advanced dùng ít hơn ~2.7× token input thật (17 417 vs 46 516) và rẻ hơn ~2.3×; ở Standard Advanced tốn hơn (~1.6×) vì nạp `User.md` vào mọi lượt mà hội thoại ngắn.
- Câu trả lời LLM dài hơn câu trả lời offline (agent tokens ~2×), nên lịch sử phình nhanh hơn → Advanced live compact nhiều hơn (Standard 0 → 5, Stress 17 → 28). Baseline live quality tăng 1 → 2 vì LLM trả lời "chưa biết" bằng câu tự nhiên không trùng danh sách marker của heuristic — minh hoạ giới hạn của quality heuristic.
- Estimator `len/4` **đánh giá thấp** token thật khoảng 1.25× (Baseline Standard 29 903 ước lượng vs 37 894 thật): tokenizer xử lý tiếng Việt có dấu tốn token hơn và mỗi message có overhead định dạng. Vì hai agent dùng cùng estimator nên so sánh tương đối vẫn đúng, nhưng không dùng estimator để tính hoá đơn.

**Rủi ro.** Kết quả live không xác định tuyệt đối dù temperature 0 (model có thể đổi phiên bản), cần chạy lại để xác nhận; mỗi lượt gửi `User.md` (dữ liệu cá nhân) lên dịch vụ ngoài — chỉ dùng dữ liệu giả của dataset; chi phí tăng theo số lượt × kích thước context nên compact/profile ngắn quan trọng hơn ở production; lỗi mạng/rate limit làm benchmark dừng (agent không âm thầm fallback về offline để tránh trộn số liệu); key chỉ nằm trong `.env` bị `.gitignore`.

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | Estimator | 5/5 |
| C2 | CRUD + đường dẫn | 10/10 |
| C3 | Compact | 15/15 |
| C4 | Baseline + counter | 10/10 |
| C5 | Persistent recall | 15/15 |
| C6 | Correction, nhiễu, tách user | 9/10 — heuristic, phụ thuộc danh sách địa danh/chức danh |
| C7 | Định nghĩa chỉ số | 10/10 |
| C8 | Giao thức benchmark | 10/10 |
| C9 | Test cá nhân | 5/5 |
| C10 | Báo cáo + bằng chứng | 9/10 |
| | **Bắt buộc** | **98/100** |
| B1 | Confidence threshold | 3/3 |
| B2 | Memory decay | 3/3 |
| B3 | Live mode | 4/4 |
| | **Bonus** | **10/10** |

Phần còn thiếu: extraction là rule-based nên sẽ bỏ sót địa danh ngoài `KNOWN_LOCATIONS` và nghề không có trong tập chức danh; field style/interests lưu nguyên văn nên có nhiễu.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Anthropic) hỗ trợ đọc đề, đề xuất thiết kế, viết code các module CP1–CP4, bonus B1/B2/B3, test cá nhân và bản nháp báo cáo. Tôi kiểm chứng bằng cách chạy `check_frozen.py`, toàn bộ test, benchmark hai lần và `diff`, in fact trích được trên từng lượt của hai dataset, thử thêm các câu ngoài dataset, và đọc lại code để tự giải thích được từng quyết định.
- **Tài liệu:** `docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, helper `lab/src/vi_text.py`.
- **Khó khăn:** tiếng Việt lược chủ ngữ và dùng "còn" vừa là từ nối vừa là phó từ, khiến luật tách mệnh đề dễ sai; cân bằng giữa lưu đủ preference (để recall "ngắn gọn") và không để `User.md` phình to (vì nó bị nạp vào mọi lượt).
