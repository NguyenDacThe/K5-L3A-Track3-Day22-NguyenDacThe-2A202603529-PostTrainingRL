"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": "Dấu trừ Unicode U+2212 bị verifier yếu bỏ qua, khiến số âm được đọc thành số dương.",
    "text": "Đáp số: \u221257",
    "answer": "57",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: -4 kiện", "-4", False),
    ("Đáp số: +27", "27", False),
    ("Đáp số:\t35", "35", False),
    ("Đáp số: 42\nKết thúc.", "42", False),
    ("Đáp số: 13\n  Đáp số: 19", "19", False),
    ("Tính 90 - 25.\nĐáp số: 65", "65", True),
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất tám ca âm khác nhau."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    assert verify_final_line(text, answer, truncated) == 0.0, "Verifier chặt phải loại ca khai thác."


@pytest.mark.parametrize("answer", ("57", "-57"))
def test_strict_accepts_canonical_signs(answer):
    assert verify_final_line(f"Đáp số: {answer}", answer) == 1.0
