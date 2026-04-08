# 🧠 tiny-agent-runtime

> A complete AI Agent runtime in a single Python file (~300 LOC). Run anywhere. Embed everywhere.

**Zero dependencies.** Only needs Python 3.8+ and an OpenAI-compatible API.

```python
from tiny_agent import Agent, tool

@tool("Calculate math expressions")
def calc(expression: str) -> str:
    return str(eval(expression))

agent = Agent(system="You are a helpful math tutor.")
print(agent.run("What is 2^10 + 42?"))
```

## Why?

Most agent frameworks are **thousands of lines** with heavy dependencies. But the core loop is simple:

```
Prompt → LLM → Tool Call → Result → LLM → ... → Final Answer
```

This project distills that loop into its essence. Perfect for:
- 🤖 **Embedded systems** — runs on Raspberry Pi, Jetson Nano
- 🧪 **Prototyping** — spin up an agent in 30 seconds
- 📚 **Learning** — read the entire source in 5 minutes
- 🔧 **Extending** — hack on it, no framework lock-in

## Features

- ✅ ReAct-style tool calling loop
- ✅ Built-in memory (conversation history)
- ✅ Streaming support
- ✅ Custom tool registration via decorators
- ✅ OpenAI-compatible API (works with any provider)
- ✅ Graceful error handling & retry
- ✅ Token usage tracking
- ✅ Zero external dependencies

## Quick Start

```bash
# Set your API key
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1  # or any compatible endpoint

# Run the demo
python tiny_agent.py
```

## Architecture

```
┌─────────────┐
│   User Input │
└──────┬──────┘
       ▼
┌─────────────┐     ┌──────────┐
│   Agent      │────▶│  Memory  │
│   (Loop)     │     └──────────┘
└──┬───────┬──┘
   │       │
   ▼       ▼
┌──────┐ ┌───────┐
│  LLM │ │ Tools │
└──┬───┘ └───┬───┘
   │         │
   └────┬────┘
        ▼
┌──────────────┐
│ Final Answer  │
└──────────────┘
```

## Advanced: Multi-Agent

```python
from tiny_agent import Agent, tool

researcher = Agent(system="You research topics thoroughly.")
writer = Agent(system="You write clear, engaging prose.")

# Chain agents together
topic = "The future of AI agents on edge devices"
research = researcher.run(f"Research: {topic}")
article = writer.run(f"Write an article based on:\n{research}")
```

## Running on Edge Devices

Works on any Python 3.8+ environment:

```bash
# Raspberry Pi / Jetson Nano
pip install --no-deps .  # nothing to install!

# Even works in MicroPython (with minor modifications)
```

## License

MIT
