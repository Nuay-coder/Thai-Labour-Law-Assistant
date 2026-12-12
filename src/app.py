"""Chatbot web interface (Gradio)

Usage:
    uv run src/app.py      # then open http://localhost:7860
"""

import html
import threading

import gradio as gr
import ollama

import rag

# ---------- Icons (24x24 outline, Lucide style) ----------
ICONS = {
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "book": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "lock": '<rect width="18" height="11" x="3" y="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "file": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>',
    "thermometer": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "wallet": '<rect width="20" height="12" x="2" y="6" rx="2"/><circle cx="12" cy="12" r="2"/><path d="M6 12h.01M18 12h.01"/>',
    "heart": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "calendar": '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4"/><path d="M8 2v4"/><path d="M3 10h18"/>',
    "help": '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/>',
    "refresh": '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
}
ACCENT = "#0d9488"  # teal-600, readable on both light and dark backgrounds
MUTED = "#64748b"
ICON_DIR = rag.ROOT / "assets" / "icons"


def icon(name: str, size: int = 18, color: str = "currentColor", width: float = 2) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


def icon_file(name: str, color: str = ACCENT) -> str:
    """Gradio buttons and example questions take icons as image files, so write the SVG to a file"""
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    path = ICON_DIR / f"{name}.svg"
    path.write_text(icon(name, 24, color), encoding="utf-8")
    return str(path)


def avatar_file() -> str:
    """Assistant avatar: an accent-coloured circle with a scales icon"""
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    path = ICON_DIR / "avatar.svg"
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<circle cx="12" cy="12" r="12" fill="{ACCENT}"/>'
        '<g transform="translate(5.5 5.5) scale(0.54)" fill="none" stroke="#fff" stroke-width="2.2" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICONS["scale"]}</g></svg>',
        encoding="utf-8")
    return str(path)


EXAMPLES = [
    ("thermometer", "ลาป่วยได้กี่วัน ได้เงินไหม"),
    ("wallet", "ทำงานมา 5 ปี ถูกเลิกจ้างได้ค่าชดเชยเท่าไหร่"),
    ("heart", "ภรรยาคลอดลูก สามีลาได้กี่วัน"),
    ("clock", "นายจ้างให้ทำโอทีวันหยุด ได้ค่าจ้างกี่เท่า"),
    ("calendar", "ลาพักร้อนได้กี่วันต่อปี"),
    ("help", "ประกันสังคมจ่ายค่าคลอดบุตรเท่าไหร่"),
]

try:
    rag.check_setup()
    SETUP_ERROR = None
except rag.SetupError as e:
    SETUP_ERROR = str(e)


def _warm_up():
    """Load the index and model into memory ahead of time so the first question is not slow"""
    try:
        rag._load()
        ollama.generate(model=rag.LLM_MODEL, prompt="", keep_alive="30m")
    except Exception as e:  # never let a failed warm-up crash the app
        print(f"warm-up ไม่สำเร็จ: {e}")


# ---------- Answering ----------
def _sources_message(result: dict) -> dict | None:
    """A collapsible message with the full text of the sections the answer cites"""
    sources = result["sources"]
    if not sources:
        return None
    body = "\n\n---\n\n".join(
        f"**มาตรา {s['section']}** · {s['chapter']}\n\n{s['text']}" for s in sources
    )
    names = ", ".join(s["section"] for s in sources)
    return {
        "role": "assistant",
        "content": body,
        "metadata": {"title": f"ดูตัวบทที่อ้างอิง · มาตรา {names}", "status": "done"},
    }


def respond(question: str, history: list):
    question = (question or "").strip()
    if not question:
        yield history, ""
        return
    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "",
         "metadata": {"title": "กำลังค้นหาตัวบทและเรียบเรียงคำตอบ", "status": "pending"}},
    ]
    yield history, ""

    try:
        for out in rag.answer_stream(question):
            if isinstance(out, str):
                history[-1] = {"role": "assistant", "content": out}
                yield history, ""
    except Exception as e:
        history[-1] = {"role": "assistant", "content":
                       f"**เกิดข้อผิดพลาด** {e}\n\nตรวจว่า Ollama ยังทำงานอยู่ด้วยคำสั่ง `ollama serve`"}
        yield history, ""
        return

    result = out
    text = result["answer"]
    if result["unverified_citations"]:
        cites = ", ".join(result["unverified_citations"])
        text += (f"\n\n> **หมายเหตุ** คำตอบอ้างถึงมาตรา {cites} ซึ่งระบบไม่ได้ค้นมา "
                 "โปรดตรวจสอบกับตัวบทอีกครั้ง")
    history[-1] = {"role": "assistant", "content": text}
    src = _sources_message(result)
    if src:
        history.append(src)
    yield history, ""


# ---------- Web page ----------
HEADER = f"""
<div class="hero">
  <div class="hero-icon">{icon("scale", 28, "#fff")}</div>
  <div>
    <h1>ถาม-ตอบ กฎหมายคุ้มครองแรงงาน</h1>
    <p>ถามเรื่องสิทธิลูกจ้างด้วยภาษาที่คุ้นเคย ระบบตอบพร้อมอ้างมาตรา และเปิดดูตัวบทจริงได้ทุกคำตอบ</p>
  </div>
</div>
<div class="chips">
  <span class="chip">{icon("book", 15)} อ้างมาตราทุกคำตอบ</span>
  <span class="chip">{icon("file", 15)} พ.ร.บ.คุ้มครองแรงงาน พ.ศ. 2541 ฉบับปรับปรุงล่าสุด</span>
</div>
<div class="notice">{icon("info", 18)}<span>{html.escape(rag.DISCLAIMER)}</span></div>
"""


def setup_error_html(message: str) -> str:
    text, _, cmd = message.partition("คำสั่ง:")
    cmd_html = f"<code>{html.escape(cmd.strip())}</code>" if cmd else ""
    return (f'<div class="setup-error">{icon("alert", 20)}<div><strong>ระบบยังไม่พร้อมใช้งาน</strong>'
            f"<p>{html.escape(text.strip())}{'คำสั่ง' if cmd else ''}</p>{cmd_html}"
            "<p>แก้แล้วเปิดแอปใหม่อีกครั้ง</p></div></div>")


FOOTER = (f'<div class="footer-note">แต่ละคำถามตอบแยกกัน ไม่จำคำถามก่อนหน้า · '
          f"โมเดล {rag.LLM_MODEL} และ {rag.EMBED_MODEL} ทำงานผ่าน Ollama · "
          "ตัวบทจากสำนักงานคณะกรรมการกฤษฎีกา</div>")

CSS = """
.gradio-container { max-width: 880px !important; margin: 0 auto !important; }
.hero { display: flex; gap: 16px; align-items: center; margin: 8px 0 14px; }
.hero-icon { flex: none; width: 52px; height: 52px; border-radius: 14px; background: #0d9488;
  display: grid; place-items: center; box-shadow: 0 6px 16px rgba(13, 148, 136, .25); }
.hero h1 { font-size: 1.55rem; font-weight: 700; margin: 0 0 4px; line-height: 1.3; }
.hero p { margin: 0; color: var(--body-text-color-subdued); line-height: 1.6; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px;
  font-size: .85rem; color: var(--body-text-color); background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); }
.chip svg { color: #0d9488; }
.notice, .setup-error { display: flex; gap: 10px; align-items: flex-start; padding: 12px 14px;
  border-radius: 12px; font-size: .9rem; line-height: 1.6; }
.notice { background: rgba(220, 38, 38, .06); border: 1.5px solid #dc2626; }
.notice svg { flex: none; color: #dc2626; margin-top: 3px; }
.setup-error { background: rgba(220, 38, 38, .08); border: 1px solid rgba(220, 38, 38, .3); margin-top: 12px; }
.setup-error svg { flex: none; color: #dc2626; margin-top: 2px; }
.setup-error p { margin: 4px 0; }
.setup-error code { display: inline-block; margin: 4px 0; padding: 4px 10px; border-radius: 6px;
  background: var(--background-fill-secondary); font-size: .9rem; }
#chat { border-radius: 16px; }
#chat .message { line-height: 1.7; }
#chat blockquote { border-left: 3px solid #f59e0b; padding: 4px 12px; margin-top: 8px;
  color: var(--body-text-color-subdued); }
#chat .placeholder-content { justify-content: center; }
#chat .placeholder-content .wrapper { text-align: center; font-size: 1rem; line-height: 1.8;
  color: var(--body-text-color-subdued); }
#chat .placeholder-content strong { font-size: 1.15rem; color: var(--body-text-color); }
#chat .examples { gap: 12px; }
#chat .example { border: 1px solid var(--border-color-primary); border-radius: 14px;
  background: var(--background-fill-secondary); padding: 14px; text-align: left;
  transition: border-color .15s, transform .15s, box-shadow .15s; }
#chat .example:hover { border-color: #0d9488; transform: translateY(-2px);
  box-shadow: 0 6px 16px rgba(13, 148, 136, .15); }
.input-row { align-items: stretch; gap: 10px; }
#question { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 4px 6px;
  background: var(--background-fill-primary); }
#question:focus-within { border-color: #0d9488; box-shadow: 0 0 0 3px rgba(13, 148, 136, .15); }
.footer-note { text-align: center; font-size: .8rem; color: var(--body-text-color-subdued); margin-top: 4px; }
footer { display: none !important; }
"""

THEME = gr.themes.Soft(
    primary_hue="teal",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("IBM Plex Sans Thai"), "Thonburi", "sans-serif"],
)

with gr.Blocks(title="ถาม-ตอบ กฎหมายคุ้มครองแรงงาน") as demo:
    gr.HTML(HEADER)
    if SETUP_ERROR:
        gr.HTML(setup_error_html(SETUP_ERROR))

    chatbot = gr.Chatbot(
        elem_id="chat",
        height=540,
        show_label=False,
        avatar_images=(None, avatar_file()),
        placeholder="<strong>เริ่มถามได้เลย</strong><br>พิมพ์คำถามเรื่องสิทธิในงาน หรือเลือกหัวข้อด้านล่าง",
        examples=[{"text": q, "icon": icon_file(name)} for name, q in EXAMPLES],
        buttons=["copy"],
    )
    with gr.Row(elem_classes="input-row"):
        msg = gr.Textbox(
            placeholder="พิมพ์คำถาม เช่น ลากิจได้กี่วัน แล้วกด Enter",
            elem_id="question",
            show_label=False,
            container=False,
            scale=8,
            submit_btn=True,
            interactive=SETUP_ERROR is None,
        )
        clear = gr.Button("เริ่มใหม่", icon=icon_file("refresh", MUTED), variant="secondary",
                          scale=1, min_width=110)
    gr.HTML(FOOTER)

    msg.submit(respond, [msg, chatbot], [chatbot, msg])
    clear.click(lambda: ([], ""), None, [chatbot, msg])
    if SETUP_ERROR is None:
        # Clicking an example question fills the input box and sends it
        def pick_example(evt: gr.SelectData):
            return evt.value["text"]

        chatbot.example_select(pick_example, None, msg).then(respond, [msg, chatbot], [chatbot, msg])

if __name__ == "__main__":
    if SETUP_ERROR:
        print(f"ระบบยังไม่พร้อม: {SETUP_ERROR}")
    else:
        threading.Thread(target=_warm_up, daemon=True).start()
    demo.launch(server_port=7860, theme=THEME, css=CSS)
