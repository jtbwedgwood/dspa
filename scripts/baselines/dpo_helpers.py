def strip_anthropic_template(text: str) -> str:
    if not text:
        return text
    stripped = text.lstrip()
    if stripped.startswith("Human:"):
        stripped = stripped[len("Human:") :].lstrip()
    stripped = stripped.rstrip()
    for marker in ("\n\nAssistant:", "\nAssistant:", "Assistant:"):
        if stripped.endswith(marker):
            stripped = stripped[: -len(marker)].rstrip()
            break
    return stripped


def extract_message_content(messages, role: str | None = None) -> str:
    if isinstance(messages, dict):
        if role is None or messages.get("role") == role:
            return messages.get("content", "") or ""
        return ""
    if isinstance(messages, list):
        if role is None:
            for item in messages:
                if isinstance(item, dict) and item.get("content"):
                    return item.get("content") or ""
            return ""
        for item in messages:
            if isinstance(item, dict) and item.get("role") == role:
                return item.get("content", "") or ""
        return ""
    if isinstance(messages, str):
        return messages
    return ""


def extract_assistant_response(messages) -> str:
    if isinstance(messages, list):
        for item in reversed(messages):
            if isinstance(item, dict) and item.get("role") == "assistant":
                return item.get("content", "") or ""
        for item in reversed(messages):
            if isinstance(item, dict) and item.get("content"):
                return item.get("content") or ""
        return ""
    if isinstance(messages, dict):
        if messages.get("role") == "assistant":
            return messages.get("content", "") or ""
        return messages.get("content", "") or ""
    if isinstance(messages, str):
        return messages
    return ""


def resolve_prompt_from_row(row, prompt_format: str) -> str:
    prompt = row.get("prompt", "") or ""
    if prompt_format == "chat_template":
        if not prompt:
            prompt = (
                extract_message_content(row.get("chosen"), role="user")
                or extract_message_content(row.get("rejected"), role="user")
            )
        prompt = strip_anthropic_template(prompt)
    return prompt


def find_subsequence(haystack: list[int], needle: list[int]) -> int | None:
    if not needle:
        return 0
    if len(needle) > len(haystack):
        return None
    for idx in range(len(haystack) - len(needle) + 1):
        if haystack[idx : idx + len(needle)] == needle:
            return idx
    return None


def compute_response_start(prompt_ids: list[int], full_ids: list[int]) -> int | None:
    if full_ids[: len(prompt_ids)] == prompt_ids:
        return len(prompt_ids)
    match_idx = find_subsequence(full_ids, prompt_ids)
    if match_idx is None:
        return None
    return match_idx + len(prompt_ids)
