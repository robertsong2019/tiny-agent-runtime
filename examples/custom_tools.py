"""
Examples of extending tiny-agent-runtime with custom tools.
"""

from tiny_agent import Agent, tool

# ─── Custom Tools ────────────────────────────────────────────────

@tool(
    "calculate",
    "Evaluate a math expression safely",
    {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Math expression (e.g. '2**10 + 42')"}
        },
        "required": ["expression"],
    },
)
def calculate(expression: str) -> str:
    """Safe math evaluation — only allows numbers and operators."""
    allowed = set("0123456789+-*/.()^ ")
    if not all(c in allowed for c in expression.replace("**", "^")):
        return "Error: Only basic math operations allowed"
    return str(eval(expression.replace("^", "**")))


@tool(
    "get_time",
    "Get current date and time",
    {"type": "object", "properties": {}, "required": []},
)
def get_time() -> str:
    from datetime import datetime
    return datetime.now().isoformat()


@tool(
    "http_get",
    "Make a GET request to a URL",
    {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "URL to fetch"}},
        "required": ["url"],
    },
)
def http_get(url: str) -> str:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.read().decode()[:3000]
    except Exception as e:
        return f"Error: {e}"


# ─── Example: Math Tutor ─────────────────────────────────────────

def math_tutor():
    agent = Agent(system="You are a friendly math tutor. Use the calculate tool to verify answers.")
    return agent.run("What is the square root of 144 plus 256?")


# ─── Example: Web Researcher ─────────────────────────────────────

def web_researcher():
    agent = Agent(system="You research topics by fetching web pages and summarizing.")
    return agent.run("Fetch https://httpbin.org/json and tell me what you find.")


# ─── Example: Multi-Agent Pipeline ───────────────────────────────

def pipeline():
    """Chain multiple agents together."""
    researcher = Agent(system="You are a research specialist. Provide detailed findings.")
    writer = Agent(system="You are a concise writer. Summarize in bullet points.")
    reviewer = Agent(system="You are a quality reviewer. Rate 1-10 and suggest improvements.")

    topic = "Why AI agents need tool use capabilities"

    research = researcher.run(f"Research this topic: {topic}")
    article = writer.run(f"Write a summary based on this research:\n\n{research}")
    review = reviewer.run(f"Review this article:\n\n{article}")

    return f"=== Article ===\n{article}\n\n=== Review ===\n{review}"


if __name__ == "__main__":
    print("=== Math Tutor ===")
    print(math_tutor())
    print("\n=== Pipeline ===")
    print(pipeline())
