"""Groq agent with RAG tools."""

import json
from typing import Dict, List

from groq import Groq
from tools import (
    create_citation_search_tool,
    create_compare_topics_tool,
    create_export_tool,
    create_list_topics_tool,
)

from src.config import Config


class CitationRagAgent:
    """Groq-powered RAG agent."""

    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.model = Config.GROQ_MODEL

        self.tools = []
        self.tool_functions = {}
        self._load_tools()

    def _load_tools(self):
        """Load all tools."""
        tool_configs = [
            create_citation_search_tool(),
            create_list_topics_tool(),
            create_compare_topics_tool(),
            create_export_tool(),
        ]

        for schema, func in tool_configs:
            self.tools.append(schema)
            self.tool_functions[schema["function"]["name"]] = func
        print(f"✅ Loaded {len(self.tools)} tools")

    def chat(self, message: str, chat_history: List[Dict] = None) -> str:
        """Chat with tool calling."""
        try:
            messages = [{"role": "system", "content": Config.SYSTEM_PROMPT}]

            if chat_history:
                messages.extend(chat_history)

            messages.append({"role": "user", "content": message})

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=2000,
            )

            response_message = response.choices[0].message

            if response_message.tool_calls:
                return self._handle_tool_calls(response_message, messages)

            return response_message.content

        except Exception as e:
            return f"❌ Agent error: {str(e)}"

    def _handle_tool_calls(self, response_message, messages: List[Dict]) -> str:
        """Execute tool calls."""
        # Manually construct message dict (avoid model_dump() issues)
        tool_calls_dict = []
        for tc in response_message.tool_calls:
            tool_calls_dict.append(
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )

        messages.append(
            {
                "role": "assistant",
                "content": response_message.content or "",
                "tool_calls": tool_calls_dict,
            }
        )

        # Execute each tool
        for tool_call in response_message.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            if func_name in self.tool_functions:
                result = self.tool_functions[func_name](**args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": result,
                    }
                )

        # Get final response
        final_response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.1, max_tokens=2000
        )

        return final_response.choices[0].message.content


_agent = None


def get_rag_agent() -> CitationRagAgent:
    """Get global RAG agent."""
    global _agent
    if _agent is None:
        _agent = CitationRagAgent()
    return _agent
