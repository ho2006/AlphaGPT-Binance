import streamlit as st


def theme():
    st.html("""<style>
:root {color-scheme: dark; --terminal-orange:#ff9d28; --terminal-line:#34383e;}
.stApp {background:#090b0e; color:#e6e9ed;}
[data-testid="stHeader"] {background:#090b0e;}
[data-testid="stSidebar"] {background:#11151a; border-right:1px solid #34383e; min-width:220px; max-width:240px;}
.stMainBlockContainer {padding:4rem 1.8rem 2rem; max-width:1800px;}
h1 {font-size:1.6rem !important; font-weight:650 !important; color:#ff9d28; letter-spacing:-.02em;}
h2 {font-size:1.14rem !important; margin-top:.5rem !important;}
h3 {font-size:1rem !important; color:#ffb75f;}
p, label, [data-testid="stMarkdownContainer"] {font-size:14px;}
[data-testid="stCaptionContainer"] {color:#aeb8c4;}
[data-testid="stVerticalBlock"] {gap:.7rem;}
[data-testid="stMetricValue"] {font-family:Consolas,'SFMono-Regular',monospace; font-size:1.55rem; font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] {color:#aeb8c4;}
[data-testid="stForm"] {border:1px solid #34383e; border-radius:2px; background:#101419; padding:1rem;}
button, input, [data-baseweb="select"]>div {border-radius:2px !important;}
button[kind="primary"], [data-testid="stBaseButton-primaryFormSubmit"] {background:#ff9d28; color:#0a0d10; font-weight:700; border-color:#ff9d28;}
button:hover {border-color:#ff9d28 !important;}
button:disabled {opacity:.5; cursor:not-allowed;}
button:focus-visible, input:focus-visible, [role="radio"]:focus-visible {outline:2px solid #ffb75f !important; outline-offset:3px;}
input, textarea {caret-color:#ff9d28; font-variant-numeric:tabular-nums;}
[data-testid="stCode"] {border:1px solid #34383e; border-radius:2px;}
[data-testid="stCode"] pre {font-size:12px; max-height:300px; overflow:auto;}
[data-baseweb="tab-list"] {gap:1.4rem; border-bottom:1px solid #34383e;}
[aria-selected="true"][role="tab"] {color:#ff9d28;}
.terminal-strip {display:flex; flex-wrap:wrap; gap:8px 24px; padding:11px 0; border-top:1px solid #34383e; border-bottom:1px solid #34383e; margin-bottom:12px; font:12px Consolas,monospace; color:#c4ced9;}
.terminal-strip strong {color:#ffb75f; font-weight:600;}
.terminal-foot {margin-top:20px; padding-top:12px; border-top:1px solid #34383e; color:#aeb8c4; font-size:12px;}
::selection {background:#854900; color:#fff;}
a {color:#ffb75f; text-underline-offset:3px;}
* {scrollbar-color:#59616c #11151a; scrollbar-width:thin;}
@media(max-width:760px) {.stMainBlockContainer {padding:4rem .8rem 1.2rem;} h1 {font-size:1.35rem !important;} .terminal-strip {gap:8px 14px;} [data-testid="stMetricValue"] {font-size:1.25rem;}}
</style>""")


def masthead(title):
    st.title(title)
    st.html('<div class="terminal-strip"><span><strong>BINANCE</strong> / USDT PERPETUAL</span><span>BTC · ETH · BNB</span><span>CUDA TRAINING</span><span>RESEARCH / 本地研究</span></div>')
