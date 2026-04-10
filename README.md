# Medical Research Assistant

A lightweight medical research assistant built with Google ADK and LangChain tools.

## Overview

This repository defines a conversational agent workflow for medicine-related research. The assistant uses:
- Google Search for initial medical information
- Wikipedia for additional context
- A validation step to ensure safety and remove unsafe advice
- A final formatter to produce a structured, user-facing response

The workflow is implemented in `agent.py` and exposed via `root_agent`.

## Key Components

- `root_agent`: Main entry point for the medical assistant system.
- `medicine_workflow`: Sequential workflow with four sub-agents:
  1. `medical_researcher` — fetches medicine-related information using Google Search
  2. `medical_knowledge_enhancer` — enriches results with Wikipedia context
  3. `safety_validator` — checks for safe, general guidance and removes harmful content
  4. `medical_response_formatter` — formats the final answer into a clean response
- `add_prompt_to_state`: Custom tool to save the user’s query into shared state

## Requirements

Dependencies are listed in `requirements.txt`:

- `google-adk==1.14.0`
- `langchain-community==0.3.27`
- `wikipedia==1.4.0`

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment variables (optional):

- `MODEL` — model name to use, defaults to `gemini-2.5-flash`

3. Provide Google Cloud authentication if you want Cloud Logging and Google ADK tools to work correctly.

## Usage

Import the agent and start the workflow in your application:

```python
from medical_research_assistant.agent import root_agent

# Example: use your runtime to drive the agent.
# Actual invocation may vary depending on Google ADK API.
# root_agent.run(...)
```

> Note: This assistant is designed for informational purposes only and is not a substitute for professional medical advice.

## Behavior and Safety

The assistant is intentionally designed to:
- Provide general medicine information only
- Avoid prescription advice
- Include uses, dosage guidance, side effects, warnings, and drug interactions
- Add extra safety checks for pregnancy, children, and elderly guidance

## Notes

- The system expects trusted sources such as WHO, NHS, and Mayo Clinic.
- The final response includes a disclaimer to consult a healthcare professional.

## License

Add your preferred license information here.
