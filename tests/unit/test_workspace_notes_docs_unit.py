"""Modular pytest unit tests for Workspace, Notes, and Document metadata services."""

from __future__ import annotations

from pathlib import Path
import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from services.document_service import (
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
)
from services.notes_service import NotesService, NoteValidationError
from services.workspace_service import WorkspaceService

pytestmark = pytest.mark.unit


def test_workspace_service_status_and_counts_persist(
    workspace_service: WorkspaceService,
    authenticated_users: dict,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    notes = NotesService(workspace_service.sqlite_manager)
    notes.create_note(ws_alice.id, "Sprint Plan", "Finish unit tests", user_id=alice.id)

    status = workspace_service.get_status(
        user_id=alice.id,
        username=alice.username,
        display_name=alice.display_name,
        workspace_id=ws_alice.id,
    )
    assert status.workspace_id == ws_alice.id
    assert status.note_count == 1
    assert status.document_count == 0
    assert status.user_id == alice.id


def test_notes_crud_and_validation_errors(
    sqlite_manager: SQLiteManager,
    authenticated_users: dict,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    notes = NotesService(sqlite_manager)

    created = notes.create_note(
        ws_alice.id, "Study Notes", "Learn pytest fixtures", tags="python", user_id=alice.id
    )
    assert created.title == "Study Notes"
    assert len(notes.list_notes(ws_alice.id, user_id=alice.id)) == 1

    updated = notes.update_note(
        ws_alice.id,
        created.id,
        "Updated Study Notes",
        "Added conftest",
        tags="python,pytest",
        user_id=alice.id,
    )
    assert updated.title == "Updated Study Notes"
    assert updated.tags == "python, pytest"
    assert notes.delete_note(ws_alice.id, created.id, user_id=alice.id) is True
    assert notes.get_note(ws_alice.id, created.id, user_id=alice.id) is None

    with pytest.raises(NoteValidationError):
        notes.create_note(ws_alice.id, "   ", "body", user_id=alice.id)
    with pytest.raises(NoteValidationError):
        notes.create_note(0, "Title", "body", user_id=alice.id)
    with pytest.raises(NoteValidationError):
        notes.update_note(ws_alice.id, 9999, "Missing", "body", user_id=alice.id)


def test_document_upload_duplicate_names_validation_and_traversal_guards(
    sqlite_manager: SQLiteManager,
    isolated_settings: Settings,
    authenticated_users: dict,
    sample_pdf_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    docs_root = isolated_settings.data_dir / "documents"
    doc_service = DocumentService(sqlite_manager, docs_root)

    first = doc_service.upload_document(
        ws_alice.id, "report.txt", b"Version one content", user_id=alice.id
    )
    second = doc_service.upload_document(
        ws_alice.id, "report.txt", b"Version two content", user_id=alice.id
    )
    assert first.document_uid != second.document_uid
    assert first.file_path != second.file_path
    assert Path(doc_service.resolve_document_path(first, user_id=alice.id)).read_bytes() == b"Version one content"

    pdf_doc = doc_service.upload_document(
        ws_alice.id, "slides.pdf", sample_pdf_factory(["Slide 1"]), user_id=alice.id
    )
    assert pdf_doc.file_type == "pdf"
    assert doc_service.delete_document(ws_alice.id, first.id, user_id=alice.id) is True
    assert not (docs_root / first.file_path).exists()

    # Reject unsupported extensions, empty files, oversized files, and traversal names
    with pytest.raises(DocumentValidationError):
        doc_service.upload_document(ws_alice.id, "script.py", b"print(1)", user_id=alice.id)
    with pytest.raises(DocumentValidationError):
        doc_service.upload_document(ws_alice.id, "empty.txt", b"", user_id=alice.id)
    with pytest.raises(DocumentValidationError):
        doc_service.validate_filename("../../etc/passwd.txt")
    with pytest.raises(DocumentValidationError):
        doc_service.validate_file_bytes(b"x" * (MAX_DOCUMENT_SIZE_BYTES + 1))

    # Containment guard catches manually corrupted DB path
    tampered = type(pdf_doc)(**{**pdf_doc.__dict__, "file_path": "../../escape.pdf"})
    with pytest.raises(DocumentValidationError):
        doc_service.resolve_document_path(tampered, user_id=alice.id)
