"""Gnani Prisma Voice Assistant view for NEXORA AI (Cycle 11)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_page_intro, render_summary_card
from components.pages.semantic_search import render_source_document_actions
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIService, AIServiceError
from services.document_service import DocumentService, format_file_size
from services.embedding_service import EmbeddingService
from services.rag_service import MAX_RAG_QUESTION_CHARS, RAGError, RAGResult, RAGService
from services.speech_service import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_DURATION_SECONDS,
    MAX_AUDIO_SIZE_BYTES,
    SUPPORTED_GNANI_LANGUAGES,
    SUPPORTED_GNANI_MODELS,
    SpeechService,
    SpeechServiceError,
    TranscriptionResult,
)
from services.workspace_service import WorkspaceStatus

VOICE_TRANSCRIPT_KEY = "nexora_voice_transcript_text"
VOICE_META_KEY = "nexora_voice_last_transcription_meta"
VOICE_STT_ERROR_KEY = "nexora_voice_stt_error"
VOICE_STT_INFO_KEY = "nexora_voice_stt_info"
VOICE_AI_ERROR_KEY = "nexora_voice_ai_error"
VOICE_AI_RESPONSE_KEY = "nexora_voice_ai_response"

_TARGET_AI_CHAT = "General AI Chat (Gemini)"
_TARGET_RAG = "Ask My Documents (RAG)"


def _get_speech_service(provided: SpeechService | None) -> SpeechService:
    """Return the injected `SpeechService` or build one from current settings."""
    if provided is not None:
        return provided
    return SpeechService(get_settings())


def _get_ai_service(provided: AIService | None) -> AIService:
    """Return the injected `AIService` or build one from current settings."""
    if provided is not None:
        return provided
    return AIService(get_settings())


def _get_rag_service(provided: RAGService | None) -> RAGService:
    """Return the injected `RAGService` or build one from current settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    sqlite_manager = SQLiteManager(settings.sqlite_db_path)
    vector_store = VectorStoreManager(settings.chroma_db_path)
    embedding_service = EmbeddingService(model_name=settings.embedding_model)
    ai_service = AIService(settings)
    return RAGService(
        sqlite_manager,
        vector_store,
        embedding_service,
        ai_service,
        default_top_k=settings.rag_top_k,
    )


def reset_voice_workspace() -> None:
    """Reset the editable transcript, transcription metadata, errors, and AI result."""
    st.session_state[VOICE_TRANSCRIPT_KEY] = ""
    st.session_state.pop(VOICE_META_KEY, None)
    st.session_state.pop(VOICE_STT_ERROR_KEY, None)
    st.session_state.pop(VOICE_STT_INFO_KEY, None)
    st.session_state.pop(VOICE_AI_ERROR_KEY, None)
    st.session_state.pop(VOICE_AI_RESPONSE_KEY, None)


def _store_transcription_result(result: TranscriptionResult) -> None:
    """Persist transcription output and metadata in session state before UI widgets render."""
    st.session_state[VOICE_TRANSCRIPT_KEY] = result.transcript
    st.session_state[VOICE_META_KEY] = {
        "filename": result.filename,
        "model": result.model,
        "language_code": result.language_code,
        "detected_language_code": result.detected_language_code,
        "request_id": result.request_id,
        "file_size_bytes": result.file_size_bytes,
        "duration_seconds": result.duration_seconds,
        "processing_time_seconds": result.processing_time_seconds,
    }
    if not result.transcript:
        st.session_state[VOICE_STT_INFO_KEY] = (
            "Audio was processed by Gnani Prisma, but no speech was detected. "
            "Record clearly or type your question in the text box below."
        )


def render_voice_assistant_page(
    status: WorkspaceStatus,
    speech_service: SpeechService | None = None,
    ai_service: AIService | None = None,
    rag_service: RAGService | None = None,
    document_service: DocumentService | None = None,
) -> None:
    """Render Gnani speech-to-text transcription, review/correction, and AI/RAG dispatch."""
    render_page_intro(
        title="Voice Assistant",
        description=(
            "Record or upload an audio clip, transcribe it with Gnani Prisma STT, "
            "review or edit the transcription, and send it to Gemini AI Chat or "
            "Ask My Documents (RAG). A manual text-input fallback is always available."
        ),
    )

    speech = _get_speech_service(speech_service)
    ai = _get_ai_service(ai_service)
    rag = _get_rag_service(rag_service)

    if VOICE_TRANSCRIPT_KEY not in st.session_state or not isinstance(
        st.session_state.get(VOICE_TRANSCRIPT_KEY), str
    ):
        st.session_state[VOICE_TRANSCRIPT_KEY] = ""

    indexed_docs: list = []
    if status.workspace_id is not None and status.user_id is not None:
        try:
            indexed_docs = rag.list_indexed_documents(
                status.workspace_id, user_id=status.user_id
            )
        except (RAGError, DatabaseError):
            indexed_docs = []

    stat_cols = st.columns(3)
    with stat_cols[0]:
        render_summary_card(
            label="Gnani STT",
            value="Ready" if speech.is_configured else "Key Missing",
            delta=f"Model: {speech.model_name}",
            caption="REST `/stt/v3` (max 30s / 10 MB per clip).",
        )
    with stat_cols[1]:
        render_summary_card(
            label="Gemini AI",
            value="Ready" if ai.is_configured else "Key Missing",
            delta=f"Model: {ai.model_name}",
            caption="Configure `GEMINI_API_KEY` in `.env` for Chat or RAG answers.",
        )
    with stat_cols[2]:
        render_summary_card(
            label="RAG Knowledge Scope",
            value=f"{len(indexed_docs)} docs",
            delta=f"Top-K: {rag.default_top_k}",
            caption="Indexed workspace documents available for voice RAG queries.",
        )

    if not speech.is_configured:
        st.warning(
            "Gnani API key is not configured (`GNANI_API_KEY` missing in `.env`). "
            "Audio transcription is disabled, but you can still use the text-input "
            "fallback below to query Gemini Chat or Ask My Documents."
        )

    with st.expander("Gnani Setup, Supported Audio Formats & Scope Limitations"):
        allowed_labels = ", ".join(
            ext.lstrip(".").upper() for ext in ALLOWED_AUDIO_EXTENSIONS
        )
        max_mb = MAX_AUDIO_SIZE_BYTES // (1024 * 1024)
        st.markdown(
            f"""
- **API Endpoint:** Synchronous Gnani Prisma REST STT (`https://api.vachana.ai/stt/v3`) via `X-API-Key-ID`.
- **Supported Audio Formats:** {allowed_labels} (maximum **{int(MAX_AUDIO_DURATION_SECONDS)} seconds** duration and **{max_mb} MB** file size per request).
- **Supported Languages:** Auto-detect (`indic-auto` on `prisma-v3.0`), `en-IN`, `hi-IN`, `mr-IN`, `bn-IN`, `gu-IN`, `pa-IN`, `kn-IN`, `te-IN`, `ta-IN`, `ml-IN`.
- **Rate Limits:** Self-serve Gnani accounts enforce 1 request/second and credit quotas.
- **Scope Limitations:** Manual push-to-record or file upload only; continuous background listening and wake-word detection are not supported.
            """
        )

    # Step 1: Audio capture & transcription (runs before text_area widget renders).
    with st.container(border=True):
        st.markdown("#### 1. Audio Input (Gnani Prisma STT)")
        cfg_col1, cfg_col2 = st.columns([2, 1])

        lang_codes = list(SUPPORTED_GNANI_LANGUAGES.keys())
        default_lang_idx = (
            lang_codes.index(speech.default_language)
            if speech.default_language in lang_codes
            else 0
        )
        with cfg_col1:
            selected_lang = st.selectbox(
                "Spoken Language",
                options=lang_codes,
                index=default_lang_idx,
                format_func=lambda code: SUPPORTED_GNANI_LANGUAGES.get(code, code),
                key="voice_language_select",
            )

        model_options = list(SUPPORTED_GNANI_MODELS)
        default_model_idx = (
            model_options.index(speech.model_name)
            if speech.model_name in model_options
            else 0
        )
        with cfg_col2:
            selected_model = st.selectbox(
                "Gnani Model",
                options=model_options,
                index=default_model_idx,
                key="voice_model_select",
            )

        input_col1, input_col2 = st.columns(2)
        with input_col1:
            recorded_audio = st.audio_input(
                "Record a short voice clip (up to 30s)",
                sample_rate=16000,
                key="voice_mic_recorder",
                disabled=not speech.is_configured,
            )
        with input_col2:
            uploaded_audio = st.file_uploader(
                "Or upload an audio file (WAV, MP3, OGG, FLAC, AAC, M4A)",
                type=[ext.lstrip(".") for ext in ALLOWED_AUDIO_EXTENSIONS],
                key="voice_file_uploader",
                disabled=not speech.is_configured,
            )

        chosen_audio = recorded_audio if recorded_audio is not None else uploaded_audio
        if chosen_audio is not None:
            audio_name = getattr(chosen_audio, "name", None) or "recorded_voice.wav"
            audio_size = getattr(chosen_audio, "size", None)
            size_hint = f" ({format_file_size(audio_size)})" if isinstance(audio_size, int) else ""
            st.caption(f"Selected audio clip: `{audio_name}`{size_hint}")

        transcribe_clicked = st.button(
            "Transcribe Audio",
            key="voice_transcribe_btn",
            type="primary",
            disabled=(chosen_audio is None) or (not speech.is_configured),
        )

        if transcribe_clicked and chosen_audio is not None:
            st.session_state.pop(VOICE_META_KEY, None)
            st.session_state.pop(VOICE_STT_ERROR_KEY, None)
            st.session_state.pop(VOICE_STT_INFO_KEY, None)
            audio_name = getattr(chosen_audio, "name", None) or "recorded_voice.wav"
            try:
                raw_bytes = chosen_audio.getvalue()
                with st.spinner("Transcribing audio with Gnani Prisma..."):
                    transcription = speech.transcribe_bytes(
                        audio_name,
                        raw_bytes,
                        language_code=selected_lang,
                        model=selected_model,
                    )
                _store_transcription_result(transcription)
            except SpeechServiceError as exc:
                st.session_state[VOICE_STT_ERROR_KEY] = str(exc)

        stt_error_slot = st.empty()
        stt_error = st.session_state.get(VOICE_STT_ERROR_KEY)
        if stt_error:
            stt_error_slot.error(str(stt_error))

        stt_info_slot = st.empty()
        stt_info = st.session_state.get(VOICE_STT_INFO_KEY)
        if stt_info:
            stt_info_slot.info(str(stt_info))

    # Step 2: Review & correct transcription (also works directly as text-input fallback).
    with st.container(border=True):
        st.markdown("#### 2. Review & Edit Transcription (or Text Fallback)")
        stt_error = st.session_state.get(VOICE_STT_ERROR_KEY)
        meta = st.session_state.get(VOICE_META_KEY)
        if isinstance(meta, dict) and not stt_error:
            meta_parts = [
                f"Source: `{meta.get('filename', '')}`",
                f"Model: `{meta.get('model', '')}`",
                f"Language: `{meta.get('detected_language_code') or meta.get('language_code', '')}`",
            ]
            if meta.get("request_id"):
                meta_parts.append(f"Request ID: `{meta['request_id']}`")
            st.caption(" | ".join(meta_parts))
        elif stt_error:
            st.caption(
                "Latest transcription attempt failed. Previous transcription metadata was "
                "cleared; any text below is preserved from an earlier entry or manual fallback."
            )
        else:
            st.caption(
                "No audio transcribed yet. Transcribe a clip above or type your "
                "question directly below as a text-input fallback."
            )

        st.text_area(
            "Transcription / Prompt (edit before sending to AI)",
            key=VOICE_TRANSCRIPT_KEY,
            height=130,
            max_chars=MAX_RAG_QUESTION_CHARS,
            placeholder="Your Gnani transcription will appear here for review, or type a question directly...",
        )

    # Step 3: Choose AI Chat or RAG target and send corrected prompt.
    with st.container(border=True):
        st.markdown("#### 3. Send Corrected Prompt to AI")
        target_mode = st.radio(
            "Destination",
            options=[_TARGET_AI_CHAT, _TARGET_RAG],
            horizontal=True,
            key="voice_target_mode",
        )

        selected_doc_id: int | None = None
        if target_mode == _TARGET_RAG:
            if not indexed_docs:
                st.info(
                    "No indexed documents are available in ChromaDB yet. Upload, "
                    "process, and index a document in **My Documents** to ask document questions."
                )
            else:
                scope_labels = ["All Indexed Documents"] + [
                    f"{doc.filename} (ID #{doc.id})" for doc in indexed_docs
                ]
                selected_scope = st.selectbox(
                    "Document Scope",
                    options=scope_labels,
                    key="voice_rag_scope_select",
                )
                if selected_scope != "All Indexed Documents":
                    idx = scope_labels.index(selected_scope) - 1
                    selected_doc_id = indexed_docs[idx].id

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            send_clicked = st.button(
                "Send to AI",
                key="voice_send_ai_btn",
                type="primary",
                use_container_width=True,
            )
        with btn_col2:
            st.button(
                "Clear Voice Workspace",
                key="voice_clear_btn",
                on_click=reset_voice_workspace,
                use_container_width=True,
            )

        if send_clicked:
            st.session_state.pop(VOICE_AI_ERROR_KEY, None)
            st.session_state.pop(VOICE_AI_RESPONSE_KEY, None)

            prompt_text = str(st.session_state.get(VOICE_TRANSCRIPT_KEY, "")).strip()
            if not prompt_text:
                st.session_state[VOICE_AI_ERROR_KEY] = (
                    "Please transcribe an audio clip or enter a prompt before sending to AI."
                )
            elif target_mode == _TARGET_AI_CHAT:
                try:
                    with st.spinner("Generating response with Gemini AI Chat..."):
                        chat_reply = ai.send_message(prompt_text)
                    st.session_state[VOICE_AI_RESPONSE_KEY] = {
                        "mode": _TARGET_AI_CHAT,
                        "prompt": prompt_text,
                        "answer": chat_reply.text,
                        "model": chat_reply.model,
                        "rag_result": None,
                    }
                except AIServiceError as exc:
                    st.session_state[VOICE_AI_ERROR_KEY] = str(exc)
            else:
                if status.workspace_id is None:
                    st.session_state[VOICE_AI_ERROR_KEY] = (
                        "Active workspace is not ready yet. Please refresh and try again."
                    )
                else:
                    try:
                        with st.spinner("Searching workspace documents and synthesizing answer..."):
                            rag_result = rag.ask_question(
                                status.workspace_id,
                                prompt_text,
                                user_id=status.user_id,
                                document_id=selected_doc_id,
                            )
                        st.session_state[VOICE_AI_RESPONSE_KEY] = {
                            "mode": _TARGET_RAG,
                            "prompt": prompt_text,
                            "answer": rag_result.answer,
                            "model": rag_result.model,
                            "rag_result": rag_result,
                        }
                    except (RAGError, AIServiceError, DatabaseError) as exc:
                        st.session_state[VOICE_AI_ERROR_KEY] = str(exc)

    ai_error_slot = st.empty()
    ai_error = st.session_state.get(VOICE_AI_ERROR_KEY)
    if ai_error:
        ai_error_slot.error(str(ai_error))

    saved_response = st.session_state.get(VOICE_AI_RESPONSE_KEY)
    if isinstance(saved_response, dict):
        with st.container(border=True):
            st.markdown("#### AI Response")
            st.caption(
                f"Mode: **{saved_response.get('mode', '')}** | "
                f"Model: `{saved_response.get('model', '')}`"
            )
            st.markdown(f"**Submitted Prompt:** {saved_response.get('prompt', '')}")
            st.divider()
            st.markdown(str(saved_response.get("answer", "")))

            rag_payload = saved_response.get("rag_result")
            if isinstance(rag_payload, RAGResult):
                if rag_payload.citation_warning:
                    st.warning(rag_payload.citation_warning)
                st.divider()
                st.markdown("##### Retrieved Document Sources")
                if not rag_payload.sources:
                    st.caption("No matching document passages were retrieved for this query.")
                else:
                    for idx, src in enumerate(rag_payload.sources, start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"**Source {src.source_number}: {src.filename}** — "
                                f"Page {src.page_number} | Chunk `{src.chunk_id}` | "
                                f"Doc ID `{src.document_id}` | Similarity `{src.similarity_score:.3f}`"
                            )
                            st.write(src.snippet)
                            if document_service is not None and status.workspace_id is not None:
                                render_source_document_actions(
                                    document_service,
                                    workspace_id=status.workspace_id,
                                    user_id=status.user_id,
                                    document_id=src.document_id,
                                    document_uid=src.document_uid,
                                    filename=src.filename,
                                    page_number=src.page_number,
                                    key_prefix=f"voice_rag_src_{idx}_{src.document_id}_{src.page_number}",
                                )
    elif not ai_error:
        st.info(
            "Voice Assistant ready: transcribe audio with Gnani Prisma (or type a "
            "prompt directly), review the text, and click **Send to AI**."
        )
