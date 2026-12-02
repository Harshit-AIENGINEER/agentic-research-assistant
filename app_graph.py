
import streamlit as st
from datetime import datetime

from langchain_core.messages import HumanMessage, AIMessage
from agent_graph import research_graph


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResearchAI | Agentic Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: #0b1020;
    color: #e5e7eb;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #26334c;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #263957;
    border-radius: 18px;
    background: linear-gradient(120deg, #172a46, #111b31 65%, #19213a);
    margin-bottom: 25px;
}

.hero-label {
    color: #8bb8ff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: 34px;
    margin: 10px 0;
    color: #f8fafc;
}

.hero p {
    color: #aab8ce;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 20px 0 12px;
}

.metric-card {
    background: #141f33;
    border: 1px solid #293954;
    padding: 17px;
    border-radius: 13px;
    min-height: 95px;
}

.metric-label {
    color: #93a4bd;
    font-size: 12px;
}

.metric-value {
    color: #f8fafc;
    font-size: 20px;
    font-weight: 700;
    margin-top: 8px;
}

div[data-testid="stChatMessage"] {
    background: #121d30;
    border: 1px solid #273650;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 12px;
}

.stChatInput textarea {
    background: #141f33 !important;
}

div[data-testid="stExpander"] {
    border: 1px solid #293954;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #354969;
}

div.stButton > button:hover {
    border-color: #70a5ff;
    color: #9dc3ff;
}

.small-note {
    color: #8191a9;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_trace" not in st.session_state:
    st.session_state.last_trace = []

if "research_count" not in st.session_state:
    st.session_state.research_count = 0


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif hasattr(block, "text"):
                parts.append(block.text)

        return "\n".join(parts)

    return str(content)


def run_research(prompt):

    trace = []
    final_answer = ""

    result = research_graph.invoke(
        {
            "messages": [HumanMessage(content=prompt)],
            "step_count": 0,
            "tool_call_count": 0
        },
        config={"recursion_limit": 25}
    )

    messages = result.get("messages", [])

    for message in messages:

        # Tool requests
        for tool_call in getattr(message, "tool_calls", []) or []:

            trace.append({
                "type": "request",
                "name": tool_call.get("name", "Unknown tool"),
                "args": tool_call.get("args", {})
            })

        # Tool results
        if getattr(message, "type", "") == "tool":

            trace.append({
                "type": "result",
                "name": getattr(message, "name", "Unknown tool"),
                "content": get_text(message.content)
            })

    # Get the latest assistant message without tool calls
    for message in reversed(messages):

        if isinstance(message, AIMessage):

            content = get_text(message.content).strip()

            if content and not getattr(message, "tool_calls", None):
                final_answer = content
                break

    return final_answer, trace


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🔬 ResearchAI")
    st.caption("Agentic Research Assistant")

    st.divider()

    st.markdown("### Research workspace")

    st.markdown("""
    **Your research agent can:**

    - 🔎 Search the web
    - 📚 Discover academic papers
    - 📄 Extract webpage content
    - 🧠 Synthesize research findings
    """)

    st.divider()

    st.markdown("### System")

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">ORCHESTRATION</div>
        <div class="metric-value">LangGraph</div>
        <br>
        <div class="metric-label">INTERFACE</div>
        <div class="metric-value">Streamlit</div>
        <br>
        <div class="metric-label">LLM RUNTIME</div>
        <div class="metric-value">Ollama</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.metric(
        "Research sessions",
        st.session_state.research_count
    )

    if st.button("🗑️ Clear conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.last_trace = []
        st.rerun()

    st.divider()

    st.markdown(
        '<p class="small-note">Local AI Research Project • v1.0</p>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------


st.markdown("""
<div class="hero">
    <h1>ResearchAI</h1>
</div>
""", unsafe_allow_html=True)



# --------------------------------------------------
# METRIC CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">RESEARCH ENGINE</div>
        <div class="metric-value">LangGraph</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">ACADEMIC DATABASE</div>
        <div class="metric-value">arXiv</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">WEB SEARCH</div>
        <div class="metric-value">Tavily</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# EXAMPLE PROMPTS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Start your research</div>',
    unsafe_allow_html=True
)

examples = [
    "Research recent papers on Retrieval-Augmented Generation.",
    "Compare Transformer and Mamba architectures.",
    "Explore recent developments in Agentic AI.",
]

prompt = None

cols = st.columns(3)

for i, example in enumerate(examples):

    with cols[i]:

        if st.button(
            example,
            key=f"example_{i}",
            use_container_width=True
        ):
            prompt = example


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Research conversation</div>',
    unsafe_allow_html=True
)

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

user_prompt = st.chat_input(
    "Ask a research question, compare papers, or explore a topic..."
)

if user_prompt:
    prompt = user_prompt


# --------------------------------------------------
# EXECUTE RESEARCH
# --------------------------------------------------

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        status = st.status(
            "Initializing research agent...",
            expanded=True
        )

        try:

            status.write("🧠 Agent is analyzing your research question...")

            final_answer, trace = run_research(prompt)

            st.session_state.last_trace = trace

            for item in trace:

                if item["type"] == "request":

                    status.write(
                        f"🔧 Calling **{item['name']}**"
                    )

                elif item["type"] == "result":

                    status.write(
                        f"✅ Completed **{item['name']}**"
                    )

            if final_answer:

                status.update(
                    label="Research completed successfully",
                    state="complete",
                    expanded=False
                )

                st.markdown(final_answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_answer
                })

                st.session_state.research_count += 1

            else:

                status.update(
                    label="No final answer received",
                    state="error"
                )

                st.error(
                    "The research graph returned no final text. "
                    "Inspect the execution trace below."
                )

            # Execution trace
            with st.expander("🔍 View agent execution trace"):

                if not trace:
                    st.warning("No tool calls were recorded.")

                for index, item in enumerate(trace):

                    st.markdown(
                        f"**{index + 1}. {item['name']}**"
                    )

                    if item["type"] == "request":
                        st.json(item["args"])

                    else:
                        st.text(item["content"][:2500])

            # Download report
            if final_answer:

                st.download_button(
                    label="⬇️ Download research report",
                    data=final_answer,
                    file_name="research_report.md",
                    mime="text/markdown"
                )

        except Exception as error:

            status.update(
                label="Research failed",
                state="error"
            )

            st.error(str(error))
            st.exception(error)
