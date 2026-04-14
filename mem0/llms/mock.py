from typing import Dict, List, Optional

from mem0.configs.llms.base import BaseLlmConfig
from mem0.llms.base import LLMBase


class MockLLM(LLMBase):
    def __init__(self, config: Optional[BaseLlmConfig] = None):
        config = config or BaseLlmConfig(model="mock")
        if config.model is None:
            config.model = "mock"
        super().__init__(config)

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        tool_choice: str = "auto",
        **kwargs,
    ):
        return '{"memory":[]}'
