"""Custom CSS for a polished, modern Streamlit chat interface.

Streamlit exposes stable ``data-testid`` attributes for its widgets. Styling
through those selectors lets us keep Streamlit's functionality (and
accessibility) while giving Nexus AI its own visual identity.
"""

CUSTOM_CSS = """
:root {
    --nexus-accent: #6C5CE7;
    --nexus-accent-2: #00D2FF;
    --nexus-bg: #0B0B12;
    --nexus-surface: #15151F;
    --nexus-surface-2: #1C1C29;
    --nexus-border: rgba(255, 255, 255, 0.08);
    --nexus-text: #E8E8F0;
    --nexus-muted: #9A9AB0;
}

.stApp {
    background:
        radial-gradient(1200px 600px at 15% -10%, rgba(108, 92, 231, 0.18), transparent 60%),
        radial-gradient(1000px 500px at 100% 0%, rgba(0, 210, 255, 0.10), transparent 55%),
        var(--nexus-bg);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 6rem;
    max-width: 1080px;
}

/* ------------------------------------------------------------- sidebar */
[data-testid="stSidebar"] {
    background: #0E0E17;
    border-right: 1px solid var(--nexus-border);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    letter-spacing: 0.2px;
}

/* ------------------------------------------------------------- headings */
.nexus-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.1rem;
}

.nexus-logo {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--nexus-accent), var(--nexus-accent-2));
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.2rem;
    color: #fff;
    box-shadow: 0 8px 24px rgba(108, 92, 231, 0.35);
}

.nexus-title {
    font-size: 1.9rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(90deg, #A99BFF, #00D2FF);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.nexus-subtitle {
    color: var(--nexus-muted);
    font-size: 0.92rem;
    margin-top: 0.15rem;
}

/* ------------------------------------------------------------- chat */
[data-testid="stChatMessage"] {
    background: var(--nexus-surface);
    border: 1px solid var(--nexus-border);
    border-radius: 18px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
}

[data-testid="stChatMessage"] p {
    line-height: 1.6;
}

[data-testid="stChatInput"] {
    border-radius: 16px;
}

[data-testid="stChatInput"] textarea {
    border-radius: 16px;
}

/* ------------------------------------------------------------- widgets */
.stButton > button {
    border-radius: 11px;
    border: 1px solid var(--nexus-border);
    background: rgba(255, 255, 255, 0.03);
    color: var(--nexus-text);
    font-weight: 500;
    transition: all 0.16s ease;
}

.stButton > button:hover {
    border-color: var(--nexus-accent);
    background: rgba(108, 92, 231, 0.16);
    color: #fff;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--nexus-accent), #4B3FD3);
    border-color: transparent;
    color: #fff;
}

[data-testid="stExpander"] {
    border: 1px solid var(--nexus-border);
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.02);
}

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed rgba(108, 92, 231, 0.6);
    border-radius: 14px;
    background: rgba(108, 92, 231, 0.06);
}

textarea, input {
    border-radius: 10px !important;
}

/* ------------------------------------------------------------- empty state */
.nexus-empty {
    border: 1px dashed var(--nexus-border);
    border-radius: 20px;
    padding: 2.4rem 1.6rem;
    text-align: center;
    background: rgba(255, 255, 255, 0.02);
    margin-top: 1rem;
}

.nexus-empty h2 {
    margin: 0 0 0.4rem 0;
    font-size: 1.4rem;
}

.nexus-empty p {
    color: var(--nexus-muted);
    margin: 0 auto 1rem auto;
    max-width: 620px;
}

.nexus-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
}

.nexus-chip {
    border: 1px solid var(--nexus-border);
    background: rgba(108, 92, 231, 0.10);
    color: var(--nexus-text);
    border-radius: 999px;
    padding: 0.4rem 0.85rem;
    font-size: 0.82rem;
}

.nexus-source {
    display: inline-block;
    background: rgba(0, 210, 255, 0.10);
    border: 1px solid rgba(0, 210, 255, 0.35);
    color: #9BE7FF;
    border-radius: 999px;
    padding: 0.15rem 0.6rem;
    font-size: 0.76rem;
    margin: 0.15rem 0.25rem 0.15rem 0;
}

.nexus-muted {
    color: var(--nexus-muted);
    font-size: 0.82rem;
}
"""
