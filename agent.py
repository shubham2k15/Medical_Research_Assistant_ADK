import os
import logging
import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import google_search
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


# --- Setup Logging and Environment ---

load_dotenv()

try:
    cloud_logging_client = google.cloud.logging.Client()
    cloud_logging_client.setup_logging()
except Exception:
    logging.basicConfig(level=logging.INFO)

model_name = os.getenv("MODEL", "gemini-2.5-flash")


# --- Custom Tool (State Management) ---

def add_prompt_to_state(
    tool_context: ToolContext, prompt: str
) -> dict[str, str]:
    """Saves the user's medical query."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] PROMPT: {prompt}")
    return {"status": "success"}


# --- Tools ---

wikipedia_tool = LangchainTool(
    tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
)


# --- Agent Definitions ---

# 1. Medical Researcher
medical_researcher = LlmAgent(
    name="medical_researcher",
    model=model_name,
    description="Fetches medicine-related information using Google Search.",
    instruction="""
You are a medical research assistant.

Collect:
- Uses
- Dosage (general adult guidance only)
- Side effects
- Warnings
- Drug interactions

Use trusted sources (WHO, NHS, Mayo Clinic).

STRICT:
- Do NOT give prescription advice.

USER QUERY:
{ PROMPT }
""",
    tools=[google_search],
    output_key="google_data"
)


# 2. Knowledge Enhancer
medical_knowledge_enhancer = LlmAgent(
    name="medical_knowledge_enhancer",
    model=model_name,
    description="Enhances research using Wikipedia.",
    instruction="""
Enhance the following:

GOOGLE_DATA:
{ google_data }

Add:
- Mechanism of action
- Background
- Drug classification

Keep it simple and factual.
""",
    tools=[wikipedia_tool],
    output_key="wiki_data"
)


# 3. Safety Validator
safety_validator = LlmAgent(
    name="safety_validator",
    model=model_name,
    description="Ensures medical safety and removes harmful info.",
    instruction="""
Review:

GOOGLE_DATA:
{ google_data }

WIKI_DATA:
{ wiki_data }

Ensure:
- Only safe, general dosage
- Remove unsafe/conflicting info
- Add warnings (pregnancy, children, elderly)

Output clean and safe data.
""",
    output_key="verified_medicine"
)


# 4. Response Formatter
medical_response_formatter = LlmAgent(
    name="medical_response_formatter",
    model=model_name,
    description="Formats final response for user.",
    instruction="""
Format VERIFIED_MEDICINE as:

- Medicine Name
- Uses
- How It Works
- Dosage (General Guidance Only)
- Side Effects
- Precautions & Warnings
- Drug Interactions
- When to See a Doctor

End with:
"This is for informational purposes only. Consult a healthcare professional before use."

VERIFIED_MEDICINE:
{ verified_medicine }
"""
)


# --- Workflow ---

medicine_workflow = SequentialAgent(
    name="medicine_workflow",
    description="Handles complete medicine query processing.",
    sub_agents=[
        medical_researcher,
        medical_knowledge_enhancer,
        safety_validator,
        medical_response_formatter
    ]
)


# --- Root Agent (Like your planetary system) ---

root_agent = Agent(
    name="medical_assistant",
    model=model_name,
    description="Main entry point for the Medical Assistant system.",
    instruction="""
- Welcome the user to the Medical Assistant.
- Ask which medicine they want to know about.
- Use 'add_prompt_to_state' to store the query.
- Then pass control to 'medicine_workflow'.
""",
    tools=[add_prompt_to_state],
    sub_agents=[medicine_workflow]
)