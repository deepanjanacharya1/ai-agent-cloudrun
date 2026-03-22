import os
import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from agent import root_agent

app = FastAPI()
session_service = InMemorySessionService()

class InputRequest(BaseModel):
    input: str

@app.post("/run")
async def run_agent(request: InputRequest):
    if not request.input.strip():
        raise HTTPException(status_code=400, detail="Input cannot be empty")

    session_id = str(uuid.uuid4())

    await session_service.create_session(
        app_name="summarizer", user_id="user", session_id=session_id
    )

    runner = Runner(
        agent=root_agent,
        app_name="summarizer",
        session_service=session_service
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=request.input)]
    )

    result_text = ""
    async for event in runner.run_async(
        user_id="user",
        session_id=session_id,
        new_message=message
    ):
        if event.is_final_response() and event.content:
            for part in event.content.parts:
                if part.text:
                    result_text += part.text

    return {"summary": result_text}

@app.get("/")
def health():
    return {"status": "ok", "agent": "summarizer"}