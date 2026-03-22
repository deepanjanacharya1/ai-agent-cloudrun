from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool

def summarize_text(text: str) -> str:
    """Summarizes the provided text. Returns a concise summary."""
    return text  # ADK + Gemini handles the actual summarization via the prompt

summarize_tool = FunctionTool(func=summarize_text)


root_agent = LlmAgent(
    name="summarizer_agent",
    model="gemini-2.5-flash",
    description="An agent that summarizes text input.",
    instruction="""You are a summarization assistant. 
    When given text, produce a clear and concise summary in 2-3 sentences. 
    Be factual and preserve the key points.""",
)