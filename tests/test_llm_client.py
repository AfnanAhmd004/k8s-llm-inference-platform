import json

import httpx
import pytest

from llm_client import GenerationConfig, VLLMClient, build_messages, parse_sse_line


def sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': d}}]})}" for d in deltas]
    return ("\n\n".join(lines + ["data: [DONE]"]) + "\n\n").encode()


def make_client(handler):
    return VLLMClient("http://vllm:8000/v1", transport=httpx.MockTransport(handler))


def test_build_messages_adds_system_prompt_and_drops_bad_turns():
    history = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "x"},
               {"role": "assistant", "content": "  "}, {"role": "assistant", "content": "hello"}]
    assert build_messages("Be brief.", history) == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert build_messages("   ", history)[0]["role"] == "user"


@pytest.mark.parametrize("line,expected", [
    ('data: {"choices":[{"delta":{"content":"Hel"}}]}', "Hel"),
    ('data: {"choices":[{"delta":{"role":"assistant"}}]}', ""),
    ("data: [DONE]", None),
    (": keep-alive", ""),
    ("data: not-json", ""),
    ('data: {"choices":[]}', ""),
])
def test_parse_sse_line(line, expected):
    assert parse_sse_line(line) == expected


def test_stream_chat_yields_deltas_and_sends_openai_body():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse("Hello", ", ", "world"),
                              headers={"content-type": "text/event-stream"})

    out = list(make_client(handler).stream_chat("chat-model", [{"role": "user", "content": "hi"}],
                                                GenerationConfig(temperature=0.2, max_tokens=32)))
    assert "".join(out) == "Hello, world"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["stream"] is True and seen["body"]["max_tokens"] == 32
    assert seen["body"]["model"] == "chat-model"


def test_stream_chat_raises_on_server_error():
    client = make_client(lambda req: httpx.Response(503, text="overloaded"))
    with pytest.raises(httpx.HTTPStatusError):
        list(client.stream_chat("m", [{"role": "user", "content": "hi"}]))


def test_list_models_and_health():
    def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(200, json={"data": [{"id": "chat-model"}, {"id": "qwen7b"}]})

    client = make_client(handler)
    assert client.health() is True
    assert client.list_models() == ["chat-model", "qwen7b"]


def test_health_false_when_unreachable():
    def handler(request):
        raise httpx.ConnectError("refused")
    assert make_client(handler).health() is False


@pytest.mark.parametrize("cfg", [GenerationConfig(temperature=3), GenerationConfig(top_p=0),
                                 GenerationConfig(max_tokens=0)])
def test_generation_config_rejects_bad_values(cfg):
    with pytest.raises(ValueError):
        cfg.validate()
