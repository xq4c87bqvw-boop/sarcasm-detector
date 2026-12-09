"""STEP 5: the chatbot, with memory and tools. It runs in the terminal. No AWS needed yet.
Needs the my_model folder, as in step 4."""
import os
import sqlite3
from pathlib import Path


HERE = Path(__file__).parent
FOLDER = HERE / "my_model"
BASE = os.getenv("MODEL_BASE", "roberta-base")   # used only if my_model lacks its small files

# ---------------------------------------------------------------- the model
ENDPOINT = os.getenv("SAGEMAKER_ENDPOINT")   # if set, the model runs on Amazon SageMaker instead of this computer

if ENDPOINT:
    import json
    import time

    import boto3

    runtime = boto3.client("sagemaker-runtime",
                           region_name=os.getenv("SAGEMAKER_REGION") or os.getenv("AWS_REGION", "us-east-1"))

    def chance_of_sarcasm(reply, earlier_posts):
        for attempt in range(6):
            try:
                r = runtime.invoke_endpoint(EndpointName=ENDPOINT, ContentType="application/json",
                                            Body=json.dumps({"reply": reply, "context": earlier_posts}))
                return json.loads(r["Body"].read())["probability"]
            except Exception as error:      # an idle serverless endpoint needs time to wake up
                if type(error).__name__ not in ("ModelError", "ReadTimeoutError", "ModelNotReadyException") or attempt == 5:
                    raise
                print("   (the endpoint is waking up...)")
                time.sleep(10)
else:
    import torch                      # only needed when the model runs here, not on SageMaker
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    REPO = os.getenv("MODEL_REPO")   # e.g. "yourname/sarcasm-model": download the model from Hugging Face instead
    if REPO or ((FOLDER / "config.json").exists() and (FOLDER / "tokenizer.json").exists()):
        source = REPO or FOLDER
        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source).eval()
    else:
        config = AutoConfig.from_pretrained(BASE, num_labels=2)
        tokenizer = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForSequenceClassification.from_pretrained(FOLDER, config=config).eval()

    def chance_of_sarcasm(reply, earlier_posts):
        if earlier_posts:
            inputs = tokenizer(reply, " ".join(reversed(earlier_posts)),
                               truncation="longest_first", max_length=160, return_tensors="pt")
        else:
            inputs = tokenizer(reply, truncation=True, max_length=160, return_tensors="pt")
        with torch.no_grad():
            return model(**inputs).logits.softmax(dim=1)[0][1].item()


# ---------------------------------------------------------------- MEMORY: a small database file
db = sqlite3.connect(HERE / "chatbot_memory.db", check_same_thread=False)   # a web page uses several threads
db.execute("CREATE TABLE IF NOT EXISTS posts (id INTEGER PRIMARY KEY, text TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS results (id INTEGER PRIMARY KEY, reply TEXT, "
           "posts TEXT, chance REAL)")
db.commit()


def thread():
    """The earlier posts remembered so far, oldest first."""
    return [row[0] for row in db.execute("SELECT text FROM posts ORDER BY id")]


# ---------------------------------------------------------------- TOOLS: things the chatbot can do
def tool_add_post(text):
    db.execute("INSERT INTO posts (text) VALUES (?)", (text,))
    db.commit()
    return f"Saved. The thread now has {len(thread())} earlier post(s)."


def tool_detect(reply):
    posts = thread()
    chance = chance_of_sarcasm(reply, posts)
    db.execute("INSERT INTO results (reply, posts, chance) VALUES (?, ?, ?)",
               (reply, " | ".join(posts), chance))
    db.commit()
    label = "SARCASM" if chance >= 0.5 else "NOT SARCASM"
    note = "" if posts else " (no earlier posts yet; add some with 'post: ...' for better context)"
    return f"{label}, chance of sarcasm {chance:.0%}, using {len(posts)} earlier post(s).{note}"


def tool_compare():
    last = db.execute("SELECT reply FROM results ORDER BY id DESC LIMIT 1").fetchone()
    if not last:
        return "There is no reply to compare yet. Type 'reply: ...' first."
    if not thread():
        return "The thread is empty. Add an earlier post with 'post: ...' first."
    with_posts = chance_of_sarcasm(last[0], thread())
    alone = chance_of_sarcasm(last[0], [])
    return (f"Reply: {last[0]}\n  with the thread: {with_posts:.0%}\n  reply alone:     {alone:.0%}\n"
            f"  the thread changed it by {with_posts - alone:+.0%}")


def tool_history():
    rows = db.execute("SELECT reply, chance FROM results ORDER BY id DESC LIMIT 5").fetchall()
    if not rows:
        return "No results yet."
    return "\n".join(f"  {chance:.0%}  {reply}" for reply, chance in reversed(rows))


def tool_clear():
    db.execute("DELETE FROM posts")
    db.commit()
    return "Thread cleared. Past results are kept."


# ---------------------------------------------------------------- THE CHATBOT: choose a tool for each message
HELP = """Commands:
  post: <text>   remember an earlier post (type them oldest first)
  reply: <text>  judge a reply, using the posts remembered so far
  compare        score the last reply with and without the posts
  history        show earlier results
  clear          forget the posts and start a new thread
  quit"""

def main():
    print("Sarcasm chatbot. Type 'help' to see the commands. I remember everything, even after you close me.")
    while True:
        message = input("\nYou: ").strip()
        lower = message.lower()
        if lower in ("quit", "exit"):
            break
        elif lower == "help":
            answer = HELP
        elif lower.startswith("post:"):
            answer = tool_add_post(message[5:].strip())
        elif lower.startswith("reply:"):
            answer = tool_detect(message[6:].strip())
        elif lower == "compare":
            answer = tool_compare()
        elif lower == "history":
            answer = tool_history()
        elif lower == "clear":
            answer = tool_clear()
        else:
            answer = "I did not understand that. Type 'help' to see the commands."
        print("Bot:", answer)


if __name__ == "__main__":   # runs only when you start this file directly
    main()
