"""
Inference configuration for Qwen3-0.6B model used in inference scheduling tests.

This configuration matches the llm-d guides/inference-scheduling e2e validation:
- https://github.com/llm-d/llm-d/blob/main/.github/scripts/e2e/e2e-validate.sh
- https://github.com/llm-d/llm-d/blob/main/guides/inference-scheduling/README.md
"""

QWEN3_INFERENCE_SCHEDULING_CONFIG = {
    "default_query_model": {
        "query_input": "Hello!  Who are you?",
        "query_output": r'.*',  # Accept any response (just validate JSON structure)
        "use_regex": True,
    },
    "chat_completions": {
        "http": {
            "endpoint": "v1/chat/completions",
            "header": "Content-Type:application/json",
            "body": '{"model": "$model_name", "messages": [{"role": "user", "content": "$query_input"}]}',
            "response_fields_map": {
                "response_output": "output",
            },
        },
    },
    "completions": {
        "http": {
            "endpoint": "v1/completions",
            "header": "Content-Type:application/json",
            "body": '{"model": "$model_name", "prompt": "$query_input"}',
            "response_fields_map": {
                "response_output": "output",
            },
        },
    },
}


# Alternative prompt for completions endpoint (matches e2e-validate.sh line 123)
QWEN3_COMPLETIONS_PROMPT = "You are a helpful AI assistant."
