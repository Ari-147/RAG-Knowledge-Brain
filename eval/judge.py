from config import JUDGE_MAX_TOKENS, JUDGE_MODEL, JUDGE_TEMPERATURE
from generation.llm import format_context, get_client, load_json_object, response_text

REPLY_FORMAT = """Reply with a single JSON object and nothing else:
{"score": <number between 0 and 1>, "reasoning": "<one or two sentences>"}"""

FAITHFULNESS_SYSTEM = f"""You check whether an answer is supported by the context it was given.

Score every claim in the answer against the context only. Do not use outside
knowledge and do not reward correctness in the world — only support by the context.
1.0 means every claim follows from the context. 0.0 means the answer is largely
unsupported. An answer that correctly declines because the context lacks the
information is fully faithful and scores 1.0.

{REPLY_FORMAT}"""

RELEVANCE_SYSTEM = f"""You check whether retrieved context addresses a query.

Judge the context, not any answer. 1.0 means the context contains what is needed
to answer the query. 0.0 means none of it addresses the query. Partial credit
applies when the context is on-topic but does not contain the answer.

{REPLY_FORMAT}"""


def judge_faithfulness(answer: str, chunks: list[dict]) -> dict:
    prompt = f"<context>\n{format_context(chunks)}\n</context>\n\n<answer>\n{answer}\n</answer>"
    return judge(FAITHFULNESS_SYSTEM, prompt)


def judge_relevance(query: str, chunks: list[dict]) -> dict:
    prompt = f"<query>\n{query}\n</query>\n\n<context>\n{format_context(chunks)}\n</context>"
    return judge(RELEVANCE_SYSTEM, prompt)


def judge(system: str, prompt: str) -> dict:
    response = get_client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=JUDGE_TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response_text(response)
    if response.stop_reason == "refusal":
        return _failed(raw, "the judge refused the request")
    result = parse_judgement(raw)
    if result["parse_error"] and response.stop_reason == "max_tokens":
        result["parse_error"] += " (response hit max_tokens)"
    return result


def parse_judgement(text: str) -> dict:
    payload = load_json_object(text)
    if payload is None:
        return _failed(text, "response was not valid JSON")
    score = payload.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return _failed(text, "JSON had no numeric 'score' field")
    if not 0.0 <= score <= 1.0:
        return _failed(text, f"score {score} outside 0-1")
    reasoning = payload.get("reasoning")
    return {
        "score": float(score),
        "reasoning": reasoning if isinstance(reasoning, str) else "",
        "parse_error": None,
    }


def _failed(text: str, reason: str) -> dict:
    return {"score": None, "reasoning": text.strip(), "parse_error": reason}
