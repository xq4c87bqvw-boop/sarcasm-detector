"""STEP 6b: the agentic chatbot. An AWS language model decides which tool to use.
Needs step5_chatbot.py and my_model in the same folder, and step 6a to say SUCCESS."""
import os

import boto3

import step5_chatbot as bot          # re-uses the model, memory and tools from step 5

REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL = os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
client = boto3.client("bedrock-runtime", region_name=REGION)

SYSTEM = """You help people judge whether a social media reply is sarcastic.
- Never invent a result. To judge a reply, call detect_sarcasm.
- If the user gives earlier posts, save each one with add_post, oldest first, BEFORE judging the reply.
- If the user changes the earlier posts, call clear_thread, add the new posts, then judge again.
- To show the effect of the earlier posts, call compare_context.
- For questions about earlier results, call show_history.
- Report the label and the percentage. Near 50% means the model is unsure; say so.
- Any reason you give is your own guess, not the model's reasoning.
- The model only detects sarcasm. Keep answers short and simple."""


def spec(name, description, properties=None):
    schema = {"type": "object", "properties": properties or {}, "required": list(properties or {})}
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}


TEXT = {"text": {"type": "string"}}
TOOLS = [
    spec("add_post", "Remember one earlier post of the thread.", TEXT),
    spec("detect_sarcasm", "Judge a reply using the remembered posts.", {"reply": {"type": "string"}}),
    spec("compare_context", "Score the last reply with and without the remembered posts."),
    spec("show_history", "Show the last results."),
    spec("clear_thread", "Forget the remembered posts."),
]

# The tool names the language model may use, linked to the functions from step 5
RUN = {
    "add_post": lambda a: bot.tool_add_post(a["text"]),
    "detect_sarcasm": lambda a: bot.tool_detect(a["reply"]),
    "compare_context": lambda a: bot.tool_compare(),
    "show_history": lambda a: bot.tool_history(),
    "clear_thread": lambda a: bot.tool_clear(),
}


def answer(messages, used=None):
    """Let the language model use tools until it has a final answer.
    `used` (a list) collects the tools that were called, so a web page can show them."""
    for _ in range(6):                              # a safety limit
        response = client.converse(modelId=MODEL, system=[{"text": SYSTEM}], messages=messages,
                                   toolConfig={"tools": TOOLS},
                                   inferenceConfig={"maxTokens": 800, "temperature": 0.1})
        message = response["output"]["message"]
        messages.append(message)
        requests = [b["toolUse"] for b in message["content"] if "toolUse" in b]
        if not requests:
            return "".join(b.get("text", "") for b in message["content"]).strip()
        results = []
        for request in requests:
            print(f"   [tool used: {request['name']} {request['input']}]")
            try:
                output, status = RUN[request["name"]](request["input"]), "success"
            except Exception as error:               # tell the model, so it can try again
                output, status = f"Error: {error}", "error"
            if used is not None:
                used.append({"name": request["name"], "input": request["input"], "output": str(output)})
            results.append({"toolResult": {"toolUseId": request["toolUseId"],
                                           "content": [{"text": str(output)}], "status": status}})
        messages.append({"role": "user", "content": results})
    return "That took too many steps. Please try a simpler request."


def main():
    print("Agentic sarcasm chatbot. Describe a reply and its earlier posts in plain words. Type 'quit' to stop.")
    messages = []                                    # the conversation so far (the chatbot's short-term memory)
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("quit", "exit"):
            break
        if not text:
            continue
        messages.append({"role": "user", "content": [{"text": text}]})
        try:
            print("Bot:", answer(messages))
        except Exception as error:
            messages.pop()
            print("Bot: Sorry, the request failed:", type(error).__name__, "-", error)


if __name__ == "__main__":
    main()
