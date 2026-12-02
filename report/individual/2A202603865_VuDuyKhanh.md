# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Vũ Duy Khánh
- MSSV: 2A202603865
- Link repo: https://github.com/khanhduyvu1/K5-L3B-Track3-Day18-VuDuyKhanh-2A202603865-MemorySystems4Agent
- Commit code đã chạy: `[điền hash sau khi commit]` (các log trong `lab/results/` sinh từ working tree dựa trên commit `fab9df1`, trước khi commit bài làm)
- Môi trường: Python 3.14.4 (đề yêu cầu ≥ 3.11), macOS 27.2.1, venv `.venv` chỉ cài bộ offline `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Không dùng API key, không gọi mạng.

Lệnh tái hiện từ root repo:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
set -o pipefail
python lab/tools/check_frozen.py                                   # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | tee lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
python lab/tools/test_lab.py -q                                    # toàn bộ: 59 passed
```

## Thiết kế CP1–CP3

**Ba lớp memory, ba nơi lưu khác nhau.**

| Lớp | Lưu ở đâu | Sống bao lâu | Code |
|---|---|---|---|
| Short-term | `messages` của thread trong `CompactMemoryManager` (RAM) | Trong một thread | `CompactMemoryManager.append/context` |
| Persistent | `<state_dir>/profiles/<slug>/User.md` (đĩa) | Qua thread mới và instance mới | `UserProfileStore` |
| Compact | `summary` của thread (RAM) thay cho lịch sử cũ | Trong một thread | `CompactMemoryManager._compact`, `summarize_messages` |

**Estimator** ([`estimate_tokens`](../../lab/src/memory_store.py)): chuẩn hoá NFC và gộp khoảng trắng, rồi lấy `ceil(số ký tự / 4)`. Chuỗi rỗng cho 0, chuỗi có nội dung cho số nguyên dương. Cùng một câu gõ dạng NFD hay NFC cho cùng kết quả. Hai agent, compact manager và benchmark đều gọi chung hàm này.

**Hồ sơ `User.md`.** Mỗi fact hiện hành là một dòng `- <Nhãn> [<key>]: <giá trị>`, ví dụ `- Nơi ở hiện tại [location]: Huế`. File dễ đọc bằng mắt, và `facts()` parse lại được bằng regex.

- `write_text` ghi nguyên byte UTF-8 qua file tạm rồi `os.replace`, nên không có file ghi dở.
- `edit_text` chỉ thay lần xuất hiện đầu tiên, trả `False` khi không tìm thấy chuỗi hoặc chuỗi tìm rỗng.
- `upsert_fact` và `remove_fact` dùng `edit_text` để sửa đúng dòng của field đó. Correction vì vậy ghi đè dòng cũ chứ không nối thêm dòng.

**Bảo vệ đường dẫn** (`path_for`):

- ID có `/`, `\`, NUL hoặc bắt đầu bằng `.` (ví dụ `../../outside`, `C:/outside`) bị từ chối bằng `ValueError`.
- ID an toàn (`[a-z0-9][a-z0-9_-]*`) dùng trực tiếp làm tên thư mục.
- ID khác (chữ hoa, dấu tiếng Việt, khoảng trắng…) thành `slug-<12 ký tự SHA-256>`. Nhờ vậy `Khanh` và `khanh` không dùng chung file, kể cả trên ổ đĩa không phân biệt hoa/thường như macOS.
- Cuối cùng kiểm tra lại `resolve().is_relative_to(root)`.

**Trích fact** (`extract_fact_candidates` → `extract_profile_signals` → `extract_profile_updates`):

1. Tách câu bằng `split_sentences`, bỏ câu hỏi (`is_question`): câu có `?`, câu kết bằng tiểu từ nghi vấn (`không/gì/đâu/nào…`), hoặc mở đầu bằng từ hỏi.
2. Câu giả định ("Nếu…", "Ví dụ…") chỉ được trích style trả lời, không trích tên, nơi ở hay nghề.
3. Tách mệnh đề theo `, ; :` và `nhưng/chứ/mà/dù/tuy`. Mỗi mệnh đề được kiểm tra:
   - **nhiễu** (`chỉ là nơi`, `đi họp`, `công tác`, `quê`, `đùa`, `anh ấy`…): bỏ qua;
   - **phủ định / thông tin cũ** (`không còn`, `không phải`, `lúc đầu`, `trước đó`, `từng`…): sinh *retraction*, tức là rút lại giá trị cũ;
   - mệnh đề chỉ chứa dấu hiệu nhiễu hoặc chỉ ngược lại câu trước (`nhưng đó chỉ là câu đùa`, `mình không sống ở đó`) sẽ vô hiệu hoá fact của mệnh đề ngay trước.
4. Mỗi fact ứng viên có một độ tin cậy (confidence). Ví dụ với nơi ở: `sống ở`/`nơi ở là`/`từ A sang B` = 0.9, `mình (đang) ở` = 0.8, `làm việc ở` = 0.6. Câu nói nước đôi (`hình như`, `có lẽ`) bị trừ 0.3. Chỉ fact có confidence ≥ `config.confidence_threshold` (0.7) mới được ghi.
5. Nơi ở: dùng `find_known_locations` kèm luật ngữ cảnh. Địa danh ngoài danh sách được nhận khi có động từ cư trú rõ và cụm từ viết hoa không thuộc chức danh. Nghề: chức danh tiếng Anh (head noun + tối đa 3 từ bổ nghĩa) hoặc tiếng Việt (`kỹ sư…`, `sinh viên…`), và phải đi ngay sau `làm/là/nghề/chuyển sang`. Tên: `mình tên là`, `tên mình là`, `gọi mình là`, `tên X` đầu mệnh đề.
6. `merge_facts` áp retraction trước. Giá trị cũ chỉ bị xoá khi **trùng** giá trị đang lưu, nên "Hà Nội không phải nơi ở" không xoá "Huế". Sau đó mới ghi fact mới. Field danh sách (`interests`, `hobbies`, `response_style`) được gộp và có giới hạn số mục. Với style, "3 bullet" thay mọi mục bullet cũ, và "ngắn gọn" loại trừ "chi tiết".

Các ca correction đi qua đúng luồng này: "không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế" (rút lại Đà Nẵng, ghi Huế); "cập nhật từ Huế sang Đà Nẵng"; "không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer"; "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer".

**Compact.** `append` thêm message rồi so `tokens(summary + messages)` với `threshold_tokens`. Chỉ khi vượt ngưỡng **và** còn message cũ hơn `keep_messages` thì `_compact` mới chạy. Khi chạy:

- phần cũ được trích fact và gộp vào fact của các lần nén trước (dòng `Fact:` không bao giờ mất);
- mỗi message user cũ đóng góp một câu giàu thông tin nhất (nhiều chữ hoa, chữ số), cắt còn 110 ký tự (dòng `Ý chính:`);
- ghi chú chỉ giữ trong ngân sách `max(32, threshold/3)` token, ưu tiên ghi chú mới;
- counter tăng đúng một lần cho thread đó.

Ngưỡng là điều kiện kích hoạt, không phải trần tuyệt đối: nếu riêng recent đã dài thì context vẫn có thể vượt ngưỡng.

**Hai agent** ([`agent_baseline.py`](../../lab/src/agent_baseline.py), [`agent_advanced.py`](../../lab/src/agent_advanced.py)):

- Trạng thái được khoá theo cặp `(user_id, thread_id)`, nên hai user trùng tên thread không thấy lịch sử của nhau. Counter `token_usage(thread_id)` cộng mọi user của thread đó.
- **Baseline**: prompt = system + **toàn bộ** lịch sử thread. Fact được suy ra bằng cách chạy cùng extractor trên lịch sử của chính thread đó. Không ghi file nào, nên `memory_file_size = 0`.
- **Advanced**: theo đúng thứ tự trích fact → `apply_signals` ghi `User.md` → append user → đo prompt (system + `User.md` + summary + recent, message hiện tại tính đúng một lần) → trả lời → append assistant → cộng counter. Câu trả lời recall đọc `User.md` từ đĩa, không đọc dict trên RAM, nên instance mới vẫn nhớ. Câu hỏi không thuộc hồ sơ thì tìm câu liên quan trong summary và recent (`retrieve_snippet`).
- Câu trả lời offline chỉ nêu giá trị hiện hành trong hồ sơ, không lặp lại câu hỏi. Nhờ vậy "Nếu ai đó nhắc Huế, Hà Nội hay product manager…" không làm response chứa các giá trị cũ đó.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt) (lần chạy 2: [`benchmark-run2.txt`](../../lab/results/benchmark-run2.txt)). Config mặc định: compact threshold = 600 token, keep = 4 message, confidence threshold = 0.7.

**Standard** (10 conversation · 101 lượt · 14 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------:|------:|------:|-----:|----:|---:|
| Baseline | 2781 | 16522 | 0.000 | 1.00 | 0   | 0 |
| Advanced | 2761 | 31345 | 1.000 | 4.96 | 653 | 0 |

**Long-context stress** (1 conversation · 16 lượt · 3 câu recall)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------:|------:|------:|-----:|----:|---:|
| Baseline | 2773 | 23558 | 0.000 | 1.00 | 0   | 0  |
| Advanced | 2796 | 9898  | 1.000 | 5.00 | 388 | 12 |

**Định nghĩa chỉ số** ([`benchmark.py`](../../lab/src/benchmark.py)):

- *Recall*: chuẩn hoá NFC + `casefold()` cả câu trả lời lẫn chuỗi kỳ vọng. Chứa đủ mọi chuỗi = 1, chứa một phần = 0.5, không chứa chuỗi nào = 0, `expected` rỗng = 0. Điểm suite là trung bình theo câu hỏi.
- *Quality 0–5* (heuristic offline, **không** phải đánh giá ngữ nghĩa của model thật): `3 × recall + concise + direct`.
  - `concise` = 1 nếu câu trả lời 1–60 token, 0.5 nếu 61–120 token, 0 nếu dài hơn.
  - `direct` = 1 nếu không né tránh (không chứa "chưa có thông tin", "không biết"…).
  - Câu trả lời rỗng = 0.
  - Giới hạn: không phát hiện fact cũ sai nằm cạnh fact đúng, không chấm văn phong.
- *Agent tokens only*: tổng `estimate(user) + estimate(assistant)` của mọi lượt, gồm cả lượt recall. Mỗi message tính một lần.
- *Prompt tokens processed*: tổng token của prompt thực sự dựng ở mỗi lượt. Baseline: system + toàn bộ lịch sử. Advanced: system + `User.md` + summary + recent.
- *Memory growth*: tổng kích thước `User.md` của mọi user trong suite, sau trừ trước. *Compactions*: tổng counter trên mọi training thread và recall thread.

**Giao thức.** Mỗi agent của mỗi suite chạy trên một `TemporaryDirectory` mới (`dataclasses.replace(config, state_dir=…)`), thư mục tự xoá khi xong. Hai agent nhận cùng dữ liệu theo cùng thứ tự. Các lượt của mỗi conversation vào một training thread riêng. Ngay sau đó, mỗi câu recall dùng một thread mới (`<agent>-<stt>-<id>-recall-<n>`). Hồ sơ được giữ qua các conversation trong cùng suite. `expected_contains` chỉ đi vào hàm chấm. Test spy của autograder xác nhận đúng thứ tự gọi, 5 thread riêng và cách cộng counter.

**Lặp lại.** Chạy benchmark hai lần: `diff lab/results/benchmark.txt lab/results/benchmark-run2.txt` không có khác biệt. Offline không có ngẫu nhiên, và state luôn bắt đầu trống.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced ghi fact xuống `User.md` trước khi trả lời. Khi trả lời, nó đọc lại file qua `profile_store.facts()`. Vì vậy `AdvancedAgent` mới tạo từ cùng `state_dir` trả lời được ở thread mới (test `test_cross_session_recall` tạo lại instance rồi hỏi). Baseline đạt recall 0 ở cả hai suite. Đó là đúng thiết kế: thread recall mới không có lịch sử, nên nó trả "chưa có thông tin…".

**Vì sao Advanced tốn hơn ở hội thoại ngắn.** Ở Standard, prompt của Advanced là 31.345 token, gấp 1,9 lần Baseline (16.522), dù *agent tokens only* gần như bằng nhau (2.761 so với 2.781).

- Mỗi lượt Advanced phải mang theo `User.md` (77 token sau conv-01, 137 token ở cuối suite với 9 field), cộng system prompt dài hơn và tiêu đề các phần.
- Mỗi thread Standard chỉ khoảng 10 lượt ngắn, không bao giờ chạm ngưỡng 600 token, nên **0 compaction**: không có gì để tiết kiệm.
- Riêng conv-01, Baseline xử lý 1.756 token prompt, Advanced 2.518 (+43%).
- Token hội thoại và token prompt khác nhau ở chỗ: hội thoại đếm mỗi message một lần, còn prompt đếm lại toàn bộ ngữ cảnh mỗi lượt. Chi phí của memory nằm ở cột prompt.

**Compact ở thread dài.** Ở stress, prompt từng lượt của Baseline tăng tuyến tính: 207 → 406 → … → 2.654 token ở lượt 16. Advanced cao hơn khoảng 65 token ở 3 lượt đầu (vì có hồ sơ). Từ lượt 4, compact bắt đầu, và prompt đi ngang quanh 600–650 token (summary 187 token + 5 message recent + hồ sơ 81 token). Tổng prompt giảm 23.558 → 9.898 (−58%) với 12 lần compact, mà recall vẫn đạt 1.0: tên "DũngCT Stress", nơi ở mới "Đà Nẵng" sau correction, "MLOps engineer", "3 bullet".

**Memory growth và fact sai.**

- Hồ sơ tăng 653 byte (Standard, 9 field) và 388 byte (stress).
- Hồ sơ không phình theo số lượt: correction ghi đè đúng dòng, field danh sách có giới hạn (interests ≤ 8, hobbies ≤ 6, style ≤ 8).
- Mỗi byte hồ sơ bị gửi lại ở **mọi** lượt, nên growth là chi phí prompt lặp lại. Thí nghiệm B1 bên dưới cho thấy chỉ thêm 17 byte đã làm prompt tăng 469 token trên suite.
- Rủi ro lớn hơn Baseline: một fact sai lọt vào `User.md` (câu đùa không có dấu hiệu "đùa", nơi công tác diễn đạt lạ) sẽ đi theo người dùng **mọi phiên**, trong khi Baseline chỉ quên. Vì thế extractor thiên về bỏ sót hơn là ghi nhầm: ngưỡng confidence, nhánh nhiễu, câu giả định bị bỏ.

**Summary mất thông tin.**

- Summary chỉ giữ dòng `Fact:` và khoảng 5 câu "ý chính" mới nhất.
- Ở stress, summary còn "Artemis III là bài toán readiness… X-59 là…" nhưng **mất** các con số của WMO (80% / 90%) và BC energy plan (20% / 50%). Một câu hỏi về xác suất El Nino sau khi nén sẽ không trả lời được.
- Dòng `Fact:` trong summary lặp lại nội dung `User.md` trong prompt của Advanced (khoảng 60 token mỗi lượt). Đây là chỗ có thể tối ưu tiếp.

**Giới hạn so khớp chuỗi và mô phỏng offline.**

- Recall chỉ kiểm tra chuỗi con. Một câu trả lời liệt kê cả nơi cũ lẫn nơi mới vẫn được điểm. Chuỗi ngắn như "AI" có thể khớp nhầm với từ vô tình chứa nó, nên câu trả lời của mình tránh nhãn chứa chuỗi kỳ vọng.
- Quality là heuristic độ dài/né tránh. Câu trả lời offline là danh sách theo mẫu: agent **nhớ** style "3 bullet" nhưng **không áp dụng** style đó khi trả lời.
- Extractor dựa trên luật và từ điển (chức danh, đồ uống/món ăn, `KNOWN_LOCATIONS` + cụm viết hoa). Cách diễn đạt ngoài mẫu sẽ bị bỏ sót.
- Token là ước lượng `ký tự/4`, không phải hoá đơn API.

**Test cá nhân** ([`test_agents.py`](../../lab/tests/student/test_agents.py), log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 12 passed). Bốn test bắt buộc dùng `tmp_path`, ép offline và tên/địa danh ngoài dataset:

1. `test_user_markdown_read_write_edit`: đọc user chưa có file; ghi; `edit_text` chỉ thay lần đầu; không thấy chuỗi thì trả `False`; `file_size` khớp số byte UTF-8; `Khanh`/`khanh` không chung file; `../escape` bị từ chối; correction "từ Cần Thơ sang Vũng Tàu" sửa đúng một dòng `[location]`.
2. `test_compact_trigger`: dưới ngưỡng thì không compact; thread dài thì ≥ 2 lần; giữ đúng 3 message recent theo thứ tự; summary còn "Hoài Nam/Quy Nhơn" từ message đầu và ngắn hơn phần bị thay; thread khác không bị ảnh hưởng.
3. `test_cross_session_recall`: Advanced tạo instance mới vẫn nhớ tên, nơi ở mới, nghề và đồ uống; không nói "Cần Thơ" cũ; user khác không thấy hồ sơ. Baseline nhớ trong thread cũ, quên ở thread mới.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; tổng prompt Advanced < ½ Baseline; prompt lượt cuối < ⅓; vẫn recall fact ở lượt đầu sau khi nén.

Ca bổ sung trong [`test_extra_cases.py`](../../lab/tests/student/test_extra_cases.py): câu nói về người thứ ba, câu giả định, nơi công tác, quê; địa danh ngoài danh sách và nghề tiếng Việt; rút lại fact mà không có giá trị thay thế; trùng tên thread giữa hai user; input dạng NFD; tính xác định; bonus B1.

**Test có bắt lỗi không?** Mình cài 4 lỗi cố ý vào một bản sao tạm của repo rồi chạy lại `test_agents.py`. Cả 4 đều bị phát hiện:

| Lỗi cài vào | Kết quả |
|---|---|
| Baseline dùng chung lịch sử cho mọi thread | 2 failed |
| Hồ sơ gắn với instance (instance mới không đọc lại được) | 1 failed |
| Compact bỏ fact của summary cũ | 1 failed |
| Không bao giờ compact | 2 failed |

**Lỗi đã tìm và sửa.** Khi đọc từng câu trả lời của benchmark (chứ không chỉ nhìn điểm), conv-05 trả "chưa có thông tin về nghề nghiệp hiện tại" dù conv-01 đã nói "Mình ở Đà Nẵng và đang làm backend engineer cho startup AI."

- Nguyên nhân: `is_question` so khớp không phân biệt hoa/thường, nên "AI." cuối câu bị hiểu là từ hỏi "ai" (who). Cả câu bị bỏ, mất luôn nơi ở và nghề.
- Cách sửa: so khớp tiểu từ nghi vấn cuối câu có phân biệt hoa/thường.
- Kiểm lại: test hồi quy `test_acronym_ai_at_sentence_end_is_not_a_question`; câu trả lời conv-05 giờ có "nghề nghiệp hiện tại: backend engineer" (đúng tại thời điểm đó; correction sang MLOps chỉ đến ở conv-06).
- Lỗi thứ hai do chính test cá nhân bắt được: điều kiện chống nhầm "chuyển sang MLOps engineer" thành địa danh ban đầu chặn quá tay, làm rơi "Quảng Ngãi" trong "sống ở Quảng Ngãi và làm kỹ sư phần mềm". Mình thu hẹp điều kiện thành: chỉ bỏ khi chính từ bị bắt thuộc chức danh.

Log core: [`pytest-core.txt`](../../lab/results/pytest-core.txt) (27 passed). Toàn bộ suite: [`pytest-all.txt`](../../lab/results/pytest-all.txt) (59 passed: 27 autograder + 12 cá nhân + 20 hạ tầng).

## Bonus và tự đánh giá

**B1 — Confidence threshold (có thực hiện).**

- Mỗi fact ứng viên có confidence (`FactCandidate.confidence`), agent lọc theo `config.confidence_threshold` (env `PROFILE_CONFIDENCE_THRESHOLD`).
- Ca thấp và cao trong test `test_bonus_confidence_threshold_filters_hedged_facts`: "Hình như mình ở Đà Lạt." (0.5) không được ghi ở ngưỡng 0.7 nhưng được ghi ở 0.4; "Mình sống ở Đà Lạt." (0.9) luôn được ghi.
- Đối chứng trên benchmark ([`bonus-confidence-0.5.txt`](../../lab/results/bonus-confidence-0.5.txt), chạy bằng `PROFILE_CONFIDENCE_THRESHOLD=0.5 python lab/src/benchmark.py`):

  | Standard · Advanced | Ngưỡng 0.7 | Ngưỡng 0.5 |
  |---|---:|---:|
  | Memory growth (bytes) | 653 | 670 |
  | Prompt tokens processed | 31.345 | 31.814 |
  | Recall | 1.000 | 1.000 |

  Ở ngưỡng 0.5, câu tạm thời "Mình đang học thêm về RAG và evaluation" (0.6) lọt vào `interests`.
- Lợi ích: hồ sơ gọn hơn, ít fact tạm thời hoặc nước đôi. Rủi ro: ngưỡng cao bỏ sót fact thật nói không chắc chắn; điểm confidence do luật gán tay, chưa hiệu chỉnh bằng dữ liệu.

**B2 — Memory decay:** không thực hiện. **B3 — Live mode:** không thực hiện (`_maybe_build_langchain_agent` ném `NotImplementedError` có ghi chú; core luôn offline).

**Tự chấm** (ước lượng theo bằng chứng; điểm cuối do TA đọc code và vấn đáp):

| Mã | Điểm tự chấm | Bằng chứng |
|---|---:|---|
| C1 | 5/5 | Estimator NFC, dùng chung, test `cp1` |
| C2 | 10/10 | CRUD, slug + hash, `ValueError`, ghi atomic |
| C3 | 15/15 | Giữ recent, kế thừa `Fact:`, counter theo thread, stress −58% prompt |
| C4 | 10/10 | Baseline nhớ/quên đúng, không tạo `User.md` |
| C5 | 15/15 | Recall sau instance mới, prompt gồm profile + summary + recent |
| C6 | 10/10 | Correction, nhiễu, câu hỏi, tách user (test core + extra) |
| C7 | 10/10 | Recall 0/0.5/1, quality 0–5 có công thức, 6 cột |
| C8 | 10/10 | Thread recall riêng, state tạm, chạy lại giống hệt |
| C9 | 5/5 | 4 test có assertion, bắt cả 4 lỗi cố ý |
| C10 | 10/10 | Báo cáo đủ mục, log thật |
| **Bắt buộc** | **100/100** | |
| Bonus | **3/10** | B1 = 3, B2 = 0, B3 = 0 |

Phần còn thiếu hoặc yếu: extractor luật bỏ sót cách nói ngoài mẫu; câu trả lời không áp dụng style đã nhớ; summary mất số liệu chi tiết; chưa có decay hay live mode.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (model Claude Opus 5.5) được dùng để đọc đề, đề xuất thiết kế và viết code trong `lab/src/`, test cá nhân. Các số liệu trong báo cáo lấy từ log chạy thật trong `lab/results/`, không chép từ ví dụ. *(Học viên: rà lại và sửa mục này cho đúng mức hỗ trợ thực tế trước khi nộp.)*
- **Cách tự kiểm chứng**: chạy autograder, test cá nhân, checker FROZEN; đọc từng câu trả lời recall và nội dung `User.md` / summary chứ không chỉ nhìn điểm; chạy benchmark hai lần và `diff`; cài 4 lỗi cố ý để xác nhận test cá nhân bắt được.
- **Tài liệu**: đề bài trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`), helper `vi_text.py` cho sẵn; tài liệu Python `re`, `unicodedata`, `tempfile`.
- **Khó khăn và quyết định**:
  - Tiếng Việt dùng "ai" vừa là từ hỏi vừa trùng với từ viết tắt AI, và "không" vừa là phủ định vừa là tiểu từ hỏi. Mình xử lý bằng cách xét vị trí cuối câu và phân biệt hoa/thường.
  - Chọn lưu fact có cấu trúc thay vì ghi chú nguyên văn, để correction ghi đè đúng một dòng và hồ sơ không phình.
  - Chọn chỉ xoá giá trị cũ khi nó trùng giá trị đang lưu, để câu kiểu "Hà Nội không phải nơi ở" không xoá nhầm nơi ở hiện tại.
  - Chấp nhận Advanced tốn prompt hơn ở hội thoại ngắn: đó là chi phí cố định của hồ sơ, và chỉ được bù lại khi thread đủ dài để compact.
