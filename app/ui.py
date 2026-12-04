"""Gradio UI for ClipMind (Week 4)."""

import os
import gradio as gr

from src.pipeline import answer_question, process_video, search_chunks


def _extract_uploaded_path(uploaded_video: str | dict | None) -> str | None:
    if isinstance(uploaded_video, dict):
        return uploaded_video.get("video") or uploaded_video.get("name")
    return uploaded_video


def _process_ui(url_or_path: str, uploaded_video: str | dict | None):
    target = (url_or_path or "").strip() or _extract_uploaded_path(uploaded_video)
    if not target:
        return None, "", "Provide a YouTube URL or upload a video file."
    try:
        result = process_video(target)
    except Exception as exc:
        raise gr.Error(f"Failed to process video: {exc}") from exc

    chapters_md = "\n".join(
        f"- **{c['timestamp']}** — {c['title']}" for c in result["chapters"]
    )
    return result, result["transcript_text"], chapters_md or "No chapters generated."


def _search_ui(state: dict | None, query: str):
    if not state:
        return "Process a video first."
    matches = search_chunks(state["chunks"], query, top_k=3)
    if not matches:
        return "No matching timestamps found."
    return "\n\n".join(
        f"**[{m['timestamp_label']}]** (score: {m['score']})\n{m['combined_text']}"
        for m in matches
    )


def _chat_ui(state: dict | None, question: str):
    if not state:
        return "Process a video first."
    response = answer_question(state["chunks"], question, top_k=3)
    return response["answer"]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="ClipMind — Multimodal Video Assistant") as demo:
        gr.Markdown("# ClipMind — Multimodal Video & Audio Assistant")
        video_state = gr.State(None)

        with gr.Row():
            url_input = gr.Textbox(
                label="YouTube URL or Local Video Path",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            video_upload = gr.Video(label="Or Upload a Video File")
            process_btn = gr.Button("Process Video", variant="primary")

        with gr.Row():
            transcript_out = gr.Textbox(label="Transcript", lines=10)
            chapters_out = gr.Markdown(label="Chapters")

        process_btn.click(
            _process_ui,
            inputs=[url_input, video_upload],
            outputs=[video_state, transcript_out, chapters_out],
        )

        with gr.Row():
            search_in = gr.Textbox(label="Timestamp Search")
            search_btn = gr.Button("Search")
        search_out = gr.Markdown()
        search_btn.click(_search_ui, inputs=[video_state, search_in], outputs=[search_out])

        with gr.Row():
            chat_in = gr.Textbox(label="Ask a Question About the Video")
            chat_btn = gr.Button("Ask")
        chat_out = gr.Textbox(label="Answer", lines=4)
        chat_btn.click(_chat_ui, inputs=[video_state, chat_in], outputs=[chat_out])

    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
