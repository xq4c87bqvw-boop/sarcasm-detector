"""STEP 6c: the chat web page (redesigned). Install once:  python -m pip install streamlit
Run with:  streamlit run step6c_chat_page.py
Needs step5_chatbot.py, step6_agent_chatbot.py and my_model (or SAGEMAKER_ENDPOINT) as before."""
import hmac
import html
import os
import re

import streamlit as st

# On Streamlit Cloud, keys pasted into "Secrets" are copied into environment variables here
for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION", "AWS_REGION",
             "MODEL_REPO", "BEDROCK_MODEL_ID", "SAGEMAKER_ENDPOINT", "SAGEMAKER_REGION", "APP_PASSWORD"):
    try:
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
    except Exception:          # no secrets file when running on your own computer
        pass

st.set_page_config(page_title="Sarcasm Detector", page_icon="🎭", layout="centered")

# Optional password, so strangers cannot spend your AWS credit: set APP_PASSWORD (in Secrets or an environment variable)
password = os.getenv("APP_PASSWORD")
if password and not st.session_state.get("unlocked"):
    st.title("🎭 Sarcasm Detector")
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state.unlocked = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    st.stop()

import step5_chatbot as bot                 # model, memory and tools
import step6_agent_chatbot as agent         # the AWS language model that chooses the tools

SARCASM = "#d9731a"     # orange: sarcastic
SINCERE = "#0f8a7d"     # teal: not sarcastic

st.markdown(f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 2.2rem; max-width: 820px;}}
.hero h1 {{font-size: 2.1rem; margin: 0 0 .15rem 0; letter-spacing: -.5px;}}
.hero p {{opacity: .75; margin: 0 0 .8rem 0; font-size: 1.02rem;}}
.badges {{display: flex; gap: .45rem; flex-wrap: wrap; margin-bottom: 1.1rem;}}
.badge {{font-size: .74rem; padding: .22rem .65rem; border-radius: 99px; border: 1px solid rgba(128,128,128,.35);
        background: rgba(128,128,128,.10);}}
.badge b {{color: {SINCERE};}}
.result {{border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: .9rem 1.05rem; margin: .6rem 0 .3rem 0;
         background: rgba(128,128,128,.07);}}
.pill {{display: inline-block; font-weight: 700; font-size: .82rem; padding: .2rem .7rem; border-radius: 99px; color: #fff;}}
.meter-head {{display: flex; justify-content: space-between; margin: .55rem 0 .25rem 0; font-size: .9rem;}}
.bar {{position: relative; height: 12px; border-radius: 99px; background: rgba(128,128,128,.25); overflow: hidden;}}
.fill {{height: 100%; border-radius: 99px;}}
.mid {{position: absolute; left: 50%; top: 0; width: 2px; height: 100%; background: rgba(255,255,255,.85);}}
.scale {{display: flex; justify-content: space-between; font-size: .7rem; opacity: .6; margin-top: .2rem;}}
.note {{font-size: .8rem; opacity: .7; margin-top: .5rem;}}
.post {{border-left: 3px solid {SINCERE}; padding: .3rem .6rem; margin: .35rem 0; font-size: .88rem;
       background: rgba(128,128,128,.08); border-radius: 0 8px 8px 0;}}
.empty {{opacity: .6; font-size: .88rem;}}
</style>
""", unsafe_allow_html=True)

EXAMPLES = {
    "Sarcastic? The 7am meeting": "Earlier post: \"The meeting is now Monday at 7am.\" Reply: \"Oh great, I just love that.\" Is the reply sarcastic?",
    "Sincere? A thank-you": "Reply: \"Thank you so much, this really helped me.\" Is it sarcastic?",
    "Does context matter?": "Earlier post: \"We all got a raise today!\" Reply: \"Oh great, I just love that.\" Compare the result with and without the earlier post.",
}

ENDPOINT = os.getenv("SAGEMAKER_ENDPOINT")
where = (f"SageMaker endpoint <b>{html.escape(ENDPOINT)}</b>" if ENDPOINT else "model on this computer")
st.markdown(f"""
<div class="hero"><h1>🎭 Sarcasm Detector</h1>
<p>Paste a reply and the posts before it. A chatbot decides which tool to use and explains the result.</p></div>
<div class="badges">
  <span class="badge">Classifier: <b>RoBERTa transformer</b></span>
  <span class="badge">Running on: <b>{where}</b></span>
  <span class="badge">Agent: <b>Amazon Bedrock</b></span>
</div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []          # what the language model sees
    st.session_state.shown = []             # what this page displays


# ---------------------------------------------------------------- result cards
def meter(label, pct, color):
    return (f'<div class="meter-head"><span>{label}</span><b>{pct}%</b></div>'
            f'<div class="bar"><div class="fill" style="width:{pct}%;background:{color}"></div><div class="mid"></div></div>')


def result_card(tool):
    """Turn a tool result into a visual card. Returns '' for tools without one."""
    out = tool["output"]
    if tool["name"] == "detect_sarcasm":
        m = re.search(r"chance of sarcasm (\d+)%", out)
        if not m:
            return ""
        pct = int(m.group(1))
        unsure = 40 <= pct <= 60
        verdict = "Sarcastic" if pct >= 50 else "Not sarcastic"
        color = SARCASM if pct >= 50 else SINCERE
        used = re.search(r"using (\d+) earlier", out)
        posts = int(used.group(1)) if used else 0
        note = ("Close to 50%: the model is unsure. " if unsure else "") + \
               (f"Used {posts} earlier post(s)." if posts else "No earlier posts were used. Adding them can change the result.")
        return (f'<div class="result"><span class="pill" style="background:{color}">{verdict}</span>'
                f'{meter("Chance of sarcasm", pct, color)}'
                f'<div class="scale"><span>sincere</span><span>sarcastic</span></div>'
                f'<div class="note">{note}</div></div>')
    if tool["name"] == "compare_context":
        w = re.search(r"with the thread:\s*(\d+)%", out)
        a = re.search(r"reply alone:\s*(\d+)%", out)
        if not (w and a):
            return ""
        wp, ap = int(w.group(1)), int(a.group(1))
        return (f'<div class="result"><b>Effect of the earlier posts</b>'
                f'{meter("With the earlier posts", wp, SARCASM if wp >= 50 else SINCERE)}'
                f'{meter("Reply alone", ap, SARCASM if ap >= 50 else SINCERE)}'
                f'<div class="note">The earlier posts changed the score by {wp - ap:+d} points.</div></div>')
    return ""


def show_tools(tools):
    if not tools:
        return
    for t in tools:
        card = result_card(t)
        if card:
            st.markdown(card, unsafe_allow_html=True)
    with st.expander("How I got this: " + ", ".join(t["name"] for t in tools)):
        for t in tools:
            st.write(f"**{t['name']}** {t['input']}")
            st.code(t["output"])


# ---------------------------------------------------------------- side bar
with st.sidebar:
    st.subheader("Remembered thread")
    posts = bot.thread()
    for post in posts:
        st.markdown(f'<div class="post">{html.escape(post)}</div>', unsafe_allow_html=True)
    if not posts:
        st.markdown('<div class="empty">No earlier posts yet. Mention them in your message.</div>', unsafe_allow_html=True)
    st.caption(f"{len(posts)} post(s) remembered")
    if st.button("Forget the thread", use_container_width=True):
        bot.tool_clear()
        st.rerun()
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages, st.session_state.shown = [], []
        st.rerun()
    st.divider()
    st.caption("The model only detects sarcasm and can be wrong. Treat results as a guess. "
               "Posts are stored on this server's database file.")

# ---------------------------------------------------------------- conversation
if not st.session_state.shown:
    st.markdown("**Try an example**")
    for label, prompt in EXAMPLES.items():
        if st.button(label, use_container_width=True):
            st.session_state.pending = prompt
            st.rerun()

for item in st.session_state.shown:
    with st.chat_message(item["role"]):
        st.markdown(item["text"])
        show_tools(item.get("tools"))

text = st.chat_input("Type a post and a reply, or ask a question") or st.session_state.pop("pending", None)
if text:
    st.session_state.shown.append({"role": "user", "text": text})
    with st.chat_message("user"):
        st.markdown(text)
    st.session_state.messages.append({"role": "user", "content": [{"text": text}]})
    used = []
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                reply = agent.answer(st.session_state.messages, used)
            st.markdown(reply)
            show_tools(used)
            st.session_state.shown.append({"role": "assistant", "text": reply, "tools": used})
            if used:
                st.rerun()                  # refresh the side bar's remembered thread
        except Exception as error:
            st.session_state.messages.pop()
            st.error(f"The request failed: {type(error).__name__} - {error}")
