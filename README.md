# Uplift Agent

A simple AI agent built with Python using the **uplift** method and the Claude Agent SDK.

## What is the Uplift Method?

The uplift method is an approach to building agents that progressively enhance their capabilities by chaining reasoning steps, tool use, and self-improvement loops — starting from a minimal base and "uplifting" toward more complex behavior incrementally.

## Project Structure

```
uplift/
├── README.md
├── agent.py          # Main agent entry point
├── tools.py          # Tool definitions
├── requirements.txt  # Python dependencies
└── .env.example      # Environment variable template
```

## Setup

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd uplift
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your Anthropic API key:
   ```bash
   cp .env.example .env
   ```

5. Run the agent:
   ```bash
   python agent.py
   ```

## How It Works

The agent uses the [Anthropic API](https://docs.anthropic.com) with a tool-use loop:

1. User sends a message
2. Agent reasons and decides which tools to call
3. Tools execute and return results
4. Agent incorporates results and continues reasoning
5. Loop repeats until the agent produces a final answer

## Requirements

- Python 3.10+
- Anthropic API key
