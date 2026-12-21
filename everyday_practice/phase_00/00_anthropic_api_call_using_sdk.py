import os
import anthropic 

# CREATING A CLIENT OBJECT OF ANTHROPIC USED TO MAKE THE HTTP REQUESTS AND RETURN RESPONSES
client = anthropic.Anthropic()

MODEL=os.environ.get("LLM_MODEL","claude-sonnet-5")

response=client.messages.create(
    model=MODEL,
    max_tokens=256,
    prompt={"Role":"User",}
)