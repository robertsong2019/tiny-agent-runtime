"""
tiny-agent-runtime: A complete AI Agent in ~300 lines.
Zero dependencies. Python 3.8+. OpenAI-compatible API.

Usage:
    export OPENAI_API_KEY=sk-...
    python tiny_agent.py
"""

import json
import sys
import os
import urllib.request
import urllib.error
from typing import Any, Callable, Dict, List, Optional, Tuple

# ─── Configuration ───────────────────────────────────────────────

API_KEY = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("AGENT_MODEL", "gpt-4o-mini")
MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "10"))
MAX_TOKENS = int(os.environ.get("AGENT_MAX_TOKENS", "2048"))


# ─── Tool Registry ───────────────────────────────────────────────

class ToolRegistry:
    """Simple decorator-based tool registry."""

    def __init__(self):
        self._tools: Dict[str, Tuple[Callable, str, dict]] = {}

    def register(self, name: str, description: str, parameters: dict):
        def decorator(fn: Callable):
            self._tools[name] = (fn, description, parameters)
            return fn
        return decorator

    def get_schemas(self) -> List[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params,
                },
            }
            for name, (_, desc, params) in self._tools.items()
        ]

    def call(self, name: str, arguments: dict) -> str:
        if name not in self._tools:
            return f"Error: Unknown tool '{name}'"
        fn, _, _ = self._tools[name]
        try:
            return str(fn(**arguments))
        except Exception as e:
            return f"Error: {e}"


# Global registry
registry = ToolRegistry()
tool = registry.register  # shortcut


# ─── Built-in Tools ──────────────────────────────────────────────

@tool(
    "shell",
    "Execute a shell command and return output",
    {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "Shell command"}},
        "required": ["command"],
    },
)
def _shell(command: str) -> str:
    import subprocess
    r = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
    return r.stdout[:2000] if r.returncode == 0 else f"EXIT {r.returncode}: {r.stderr[:500]}"


@tool(
    "think",
    "Think step by step about a problem (internal reasoning)",
    {
        "type": "object",
        "properties": {"thought": {"type": "string", "description": "Your reasoning"}},
        "required": ["thought"],
    },
)
def _think(thought: str) -> str:
    return "Noted."  # The value is in the LLM seeing its own reasoning


@tool(
    "read_file",
    "Read a file's contents",
    {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "File path"}},
        "required": ["path"],
    },
)
def _read_file(path: str) -> str:
    with open(path, "r") as f:
        return f.read()[:5000]


# ─── LLM Client (stdlib only) ────────────────────────────────────

def llm_call(messages: List[dict], tools: Optional[List[dict]] = None) -> dict:
    """Make an OpenAI-compatible API call using only stdlib."""
    body: Dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        raise RuntimeError(f"API error {e.code}: {error_body[:500]}")


# ─── Memory ──────────────────────────────────────────────────────

class Memory:
    """Sliding window conversation memory."""

    def __init__(self, max_messages: int = 50):
        self.messages: List[dict] = []
        self.max_messages = max_messages

    def add(self, role: str, content: Any, **kwargs) -> dict:
        msg = {"role": role, "content": content, **kwargs}
        self.messages.append(msg)
        # Trim old messages (keep system prompt)
        if len(self.messages) > self.max_messages:
            self.messages = [self.messages[0]] + self.messages[-(self.max_messages - 1):]
        return msg

    def add_tool_result(self, tool_call_id: str, result: str) -> dict:
        msg = {"role": "tool", "tool_call_id": tool_call_id, "content": result}
        self.messages.append(msg)
        return msg

    def get(self) -> List[dict]:
        return self.messages.copy()

    def clear(self):
        self.messages = []


# ─── Agent ────────────────────────────────────────────────────────

class Agent:
    """
    A minimal ReAct-style AI agent.
    
    Usage:
        agent = Agent(system="You are a helpful assistant.")
        result = agent.run("What's the weather?")
    """

    def __init__(
        self,
        system: str = "You are a helpful AI assistant. Use tools when needed.",
        model: Optional[str] = None,
        max_turns: int = MAX_TURNS,
        tools: Optional[ToolRegistry] = None,
    ):
        self.model = model or MODEL
        self.max_turns = max_turns
        self.memory = Memory()
        self.tools = tools or registry
        self.total_tokens = 0

        self.memory.add("system", system)

    def run(self, prompt: str, stream: bool = False) -> str:
        """Run the agent loop: prompt → LLM → tools → ... → answer."""
        self.memory.add("user", prompt)

        for turn in range(self.max_turns):
            tool_schemas = self.tools.get_schemas()
            response = llm_call(self.memory.get(), tools=tool_schemas if tool_schemas else None)

            # Track usage
            usage = response.get("usage", {})
            self.total_tokens += usage.get("total_tokens", 0)

            choice = response["choices"][0]
            message = choice["message"]

            # Check if done (no tool calls)
            tool_calls = message.get("tool_calls")
            if not tool_calls:
                content = message.get("content", "")
                self.memory.add("assistant", content)
                return content

            # Process tool calls
            self.memory.messages.append(message)
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"]["arguments"])
                print(f"  🔧 {fn_name}({json.dumps(fn_args)[:80]})", file=sys.stderr)

                result = self.tools.call(fn_name, fn_args)
                self.memory.add_tool_result(tc["id"], result)

        return "⚠️ Agent reached maximum turns without completing."

    def chat(self) -> None:
        """Interactive chat mode."""
        print("🧠 Tiny Agent Runtime — type 'quit' to exit\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Bye!")
                break
            if user_input.lower() in ("quit", "exit", "q"):
                print("👋 Bye!")
                break
            if not user_input:
                continue

            response = self.run(user_input)
            print(f"\n🤖 {response}\n")
            print(f"   [tokens: {self.total_tokens}]", file=sys.stderr)


# ─── Entry Point ──────────────────────────────────────────────────

def demo():
    """Run a quick demo showing agent capabilities."""
    print("🧪 Tiny Agent Runtime — Demo\n")

    agent = Agent(system="You are a creative coding assistant. Be concise.")

    # Demo 1: Simple question
    print("--- Demo 1: Knowledge ---")
    r = agent.run("Explain the ReAct pattern in AI agents in 2 sentences.")
    print(f"→ {r}\n")

    # Demo 2: Tool use
    print("--- Demo 2: Tool Use ---")
    agent2 = Agent(system="You use tools to answer questions.")
    r = agent2.run("What files are in the current directory? Use shell to check.")
    print(f"→ {r}\n")

    print(f"Total tokens used: {agent.total_tokens + agent2.total_tokens}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--chat":
        Agent().chat()
    elif len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo()
    else:
        print(
            "Usage:\n"
            "  python tiny_agent.py --chat    # Interactive mode\n"
            "  python tiny_agent.py --demo    # Run demo\n"
            "\n"
            "Environment:\n"
            "  OPENAI_API_KEY    - Your API key\n"
            "  OPENAI_BASE_URL   - API endpoint (default: OpenAI)\n"
            "  AGENT_MODEL       - Model name (default: gpt-4o-mini)\n"
            "  AGENT_MAX_TURNS   - Max tool-use turns (default: 10)\n"
        )
