"""Notes management view for NEXORA AI (Cycle 5)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_page_intro
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, NoteRecord, SQLiteManager
from services.notes_service import NotesService, NoteValidationError
from services.workspace_service import WorkspaceStatus

_SELECTED_NOTE_KEY = "nexora_selected_note_id"
_CONFIRM_DELETE_NOTE_KEY = "nexora_confirm_delete_note_id"
_NOTES_FLASH_KEY = "nexora_notes_flash"


def _get_notes_service(provided: NotesService | None) -> NotesService:
    if provided is not None:
        return provided
    settings = get_settings()
    return NotesService(SQLiteManager(settings.sqlite_db_path))


def _resolve_selected_note(
    notes: list[NoteRecord],
) -> NoteRecord | None:
    if not notes:
        st.session_state.pop(_SELECTED_NOTE_KEY, None)
        return None
    selected_id = st.session_state.get(_SELECTED_NOTE_KEY)
    for note in notes:
        if note.id == selected_id:
            return note
    st.session_state[_SELECTED_NOTE_KEY] = notes[0].id
    return notes[0]


def render_notes_page(
    status: WorkspaceStatus,
    notes_service: NotesService | None = None,
) -> None:
    """Render the interactive Notes CRUD workspace connected to SQLite."""
    render_page_intro(
        title="Notes",
        description=(
            "Create, edit, organize, and delete personal notes stored locally "
            "in your NEXORA SQLite workspace."
        ),
    )

    flash_msg = st.session_state.pop(_NOTES_FLASH_KEY, None)
    if flash_msg:
        st.success(flash_msg)

    if status.workspace_id is None or status.user_id is None:
        st.error("Authentication required. Please sign in to access your Notes.")
        return

    workspace_id = status.workspace_id
    user_id = status.user_id
    service = _get_notes_service(notes_service)

    try:
        notes = service.list_notes(workspace_id, user_id=user_id)
    except DatabaseError as exc:
        st.error(f"Could not load saved notes: {exc}")
        return

    left_col, right_col = st.columns([1, 1.2])

    with left_col:
        with st.container(border=True):
            st.markdown("#### Create New Note")
            with st.form("create_note_form", clear_on_submit=True):
                new_title = st.text_input(
                    "Title",
                    max_chars=200,
                    placeholder="e.g., Cycle 5 Architecture Notes",
                )
                new_tags = st.text_input(
                    "Tags (optional, comma-separated)",
                    max_chars=200,
                    placeholder="e.g., research, study",
                )
                new_content = st.text_area(
                    "Content",
                    height=130,
                    placeholder="Write your note content here...",
                )
                create_submitted = st.form_submit_button(
                    "Save Note",
                    use_container_width=True,
                )

            if create_submitted:
                try:
                    created = service.create_note(
                        workspace_id=workspace_id,
                        title=new_title,
                        content=new_content,
                        tags=new_tags,
                        user_id=user_id,
                    )
                    st.session_state[_SELECTED_NOTE_KEY] = created.id
                    st.session_state.pop(_CONFIRM_DELETE_NOTE_KEY, None)
                    st.session_state[_NOTES_FLASH_KEY] = (
                        f"Saved note '{created.title}'."
                    )
                    st.rerun()
                except (NoteValidationError, DatabaseError) as exc:
                    st.error(str(exc))

        st.markdown(f"#### Saved Notes ({len(notes)})")
        if not notes:
            render_empty_state(
                title="No Saved Notes Yet",
                message=(
                    "Create your first note using the form above. All notes are "
                    "persisted in your local SQLite database."
                ),
                next_step="Ready now (SQLite notes persistence active)",
            )
        else:
            for note in notes:
                with st.container(border=True):
                    st.markdown(f"**{note.title}**")
                    if note.tags:
                        st.caption(f"Tags: {note.tags}")
                    st.caption(f"Updated: `{note.updated_at}`")
                    if note.content:
                        preview = (
                            f"{note.content[:110]}..."
                            if len(note.content) > 110
                            else note.content
                        )
                        st.write(preview)
                    if st.button(
                        "Open / Edit",
                        key=f"select_note_{note.id}",
                        use_container_width=True,
                    ):
                        st.session_state[_SELECTED_NOTE_KEY] = note.id
                        st.session_state.pop(_CONFIRM_DELETE_NOTE_KEY, None)
                        st.rerun()

    with right_col:
        selected_note = _resolve_selected_note(notes)
        if selected_note is None:
            with st.container(border=True):
                st.markdown("#### Note Editor")
                st.info("Select a saved note on the left or create a new note to edit it here.")
        else:
            with st.container(border=True):
                st.markdown(f"#### Edit Note #{selected_note.id}")
                st.caption(
                    f"Created: `{selected_note.created_at}` | "
                    f"Updated: `{selected_note.updated_at}`"
                )
                with st.form(f"edit_note_form_{selected_note.id}"):
                    edit_title = st.text_input(
                        "Edit Title",
                        value=selected_note.title,
                        max_chars=200,
                    )
                    edit_tags = st.text_input(
                        "Edit Tags",
                        value=selected_note.tags,
                        max_chars=200,
                    )
                    edit_content = st.text_area(
                        "Edit Content",
                        value=selected_note.content,
                        height=180,
                    )
                    update_submitted = st.form_submit_button(
                        "Update Note",
                        use_container_width=True,
                    )

                if update_submitted:
                    try:
                        updated = service.update_note(
                            workspace_id=workspace_id,
                            note_id=selected_note.id,
                            title=edit_title,
                            content=edit_content,
                            tags=edit_tags,
                            user_id=user_id,
                        )
                        st.session_state[_NOTES_FLASH_KEY] = (
                            f"Updated note '{updated.title}'."
                        )
                        st.rerun()
                    except (NoteValidationError, DatabaseError) as exc:
                        st.error(str(exc))

                st.divider()
                if st.session_state.get(_CONFIRM_DELETE_NOTE_KEY) != selected_note.id:
                    if st.button(
                        "Delete Note",
                        key=f"request_delete_note_{selected_note.id}",
                        use_container_width=True,
                    ):
                        st.session_state[_CONFIRM_DELETE_NOTE_KEY] = selected_note.id
                        st.rerun()
                else:
                    st.warning(
                        f"Delete note '{selected_note.title}'? This action cannot be undone."
                    )
                    confirm_col, cancel_col = st.columns(2)
                    with confirm_col:
                        if st.button(
                            "Confirm Delete",
                            key=f"confirm_delete_note_{selected_note.id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                deleted_title = selected_note.title
                                service.delete_note(
                                    workspace_id,
                                    selected_note.id,
                                    user_id=user_id,
                                )
                                st.session_state.pop(_CONFIRM_DELETE_NOTE_KEY, None)
                                st.session_state.pop(_SELECTED_NOTE_KEY, None)
                                st.session_state[_NOTES_FLASH_KEY] = (
                                    f"Deleted note '{deleted_title}'."
                                )
                                st.rerun()
                            except (NoteValidationError, DatabaseError) as exc:
                                st.error(str(exc))
                    with cancel_col:
                        if st.button(
                            "Cancel",
                            key=f"cancel_delete_note_{selected_note.id}",
                            use_container_width=True,
                        ):
                            st.session_state.pop(_CONFIRM_DELETE_NOTE_KEY, None)
                            st.rerun()
