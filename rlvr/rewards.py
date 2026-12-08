"""Conversational reward callbacks for TRL."""

from .verifiers import _valid_token_id, _validate_completion_ids, parse_final_line, verify_final_line


def _completion_texts(completions):
    if not isinstance(completions, list):
        raise ValueError("Expected a list of conversational completions")
    texts = []
    for completion in completions:
        if (
            not isinstance(completion, list) or len(completion) != 1
            or not isinstance(completion[0], dict)
            or not isinstance(completion[0].get("content"), str)
        ):
            raise ValueError("Expected one message with string content per completion")
        texts.append(completion[0]["content"])
    return texts


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _completion_texts(completions)
    if (not isinstance(answer, list) or not isinstance(completion_ids, list)
            or len(texts) != len(answer) or len(texts) != len(completion_ids)
            or any(not isinstance(value, str) for value in answer)):
        raise ValueError("Expected matching batches of completions, answers, and token IDs")

    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("Expected a positive maximum length")
    eos_token_id = kwargs.get("eos_token_id")
    eos_token_ids = kwargs.get("eos_token_ids")
    eos = set()
    if eos_token_ids is not None:
        _validate_completion_ids(eos_token_ids)
        eos.update(eos_token_ids)
    if eos_token_id is not None:
        if not _valid_token_id(eos_token_id):
            raise ValueError("Invalid EOS token ID")
        eos.add(eos_token_id)

    scores = []
    for text, expected, token_ids in zip(texts, answer, completion_ids, strict=True):
        _validate_completion_ids(token_ids)
        truncated = len(token_ids) >= max_len and eos.isdisjoint(token_ids)
        scores.append(verify_final_line(text, expected, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _completion_texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if (not isinstance(completion_ids, list) or type(max_len) is not int
            or type(cache) is not int or not 1 <= cache <= max_len):
        raise ValueError("Expected a token batch and 1 <= cache <= max_len")
    start = max_len - cache
    penalties = []
    for token_ids in completion_ids:
        _validate_completion_ids(token_ids)
        excess = min(cache, max(0, len(token_ids) - start))
        penalties.append(-excess / cache)
    return penalties
