"""Modular pytest unit tests for Cycle 14 authentication and cross-user isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.auth_service import (
    AuthenticationError,
    AuthService,
    AuthValidationError,
    hash_password,
    verify_password,
)
from services.chunking_service import TextChunker
from services.document_service import DocumentService, DocumentValidationError
from services.embedding_service import EmbeddingService
from services.indexing_service import VectorIndexingService
from services.notes_service import NotesService, NoteValidationError
from services.pdf_service import PDFProcessingService
from services.semantic_search_service import SemanticSearchService

pytestmark = pytest.mark.unit


def test_password_hashing_and_session_lifecycle(
    sqlite_manager: SQLiteManager,
    isolated_settings: Settings,
) -> None:
    pw = "MySecurePass42!"
    h1 = hash_password(pw)
    h2 = hash_password(pw)
    assert h1.startswith("scrypt$") and h1 != h2
    assert verify_password(pw, h1) is True
    assert verify_password("WrongPass42!", h1) is False

    auth = AuthService(
        sqlite_manager, session_secret=isolated_settings.auth_secret_key, session_ttl_seconds=3600
    )
    with pytest.raises(AuthValidationError):
        auth.register_user("x", "bad-email", "weak")

    user = auth.register_user("devuser", "dev@example.com", pw, display_name="Dev User")
    with pytest.raises(AuthValidationError):
        auth.register_user("devuser", "other@example.com", pw)

    login_res = auth.login("devuser", pw)
    assert auth.validate_session(login_res.token) is not None
    assert auth.validate_session(login_res.token + "tamper") is None

    # Expiry revokes session automatically
    future = datetime.now(timezone.utc) + timedelta(hours=2)
    assert auth.validate_session(login_res.token, now=future) is None
    assert auth.validate_session(login_res.token) is None

    login2 = auth.login("dev@example.com", pw)
    assert auth.logout(login2.token) is True
    assert auth.validate_session(login2.token) is None

    with pytest.raises(AuthenticationError):
        auth.login("devuser", "WrongPass99!")


def test_two_user_isolation_notes_documents_and_vectors(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    sample_pdf_factory,
) -> None:
    alice = authenticated_users["alice"]
    bob = authenticated_users["bob"]
    ws_alice = authenticated_users["ws_alice"]
    ws_bob = authenticated_users["ws_bob"]

    notes_svc = NotesService(sqlite_manager)
    doc_svc = DocumentService(
        sqlite_manager, isolated_settings.data_dir / "documents", vector_store=vector_store
    )
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)
    embed_svc = EmbeddingService(model=fake_embedding_model)
    idx_svc = VectorIndexingService(
        sqlite_manager, vector_store, TextChunker(chunk_size=180, chunk_overlap=20), embed_svc
    )
    search_svc = SemanticSearchService(
        sqlite_manager, vector_store, embed_svc, default_min_similarity=0.0
    )

    alice_note = notes_svc.create_note(
        ws_alice.id, "Alice Secret", "Project Apollo", user_id=alice.id
    )
    alice_doc = doc_svc.upload_document(
        ws_alice.id,
        "apollo.pdf",
        sample_pdf_factory(["Project Apollo secret plan for Alice."]),
        user_id=alice.id,
    )
    pdf_svc.process_document(ws_alice.id, alice_doc.id, user_id=alice.id)
    idx_svc.index_document(ws_alice.id, alice_doc.id, user_id=alice.id)

    # Bob cannot read/edit/delete Alice's note or document even if guessing ws_alice.id
    assert notes_svc.list_notes(ws_bob.id, user_id=bob.id) == []
    assert notes_svc.list_notes(ws_alice.id, user_id=bob.id) == []
    assert notes_svc.get_note(ws_alice.id, alice_note.id, user_id=bob.id) is None
    with pytest.raises(NoteValidationError):
        notes_svc.update_note(ws_alice.id, alice_note.id, "X", "Y", user_id=bob.id)
    assert notes_svc.delete_note(ws_alice.id, alice_note.id, user_id=bob.id) is False

    assert doc_svc.list_documents(ws_alice.id, user_id=bob.id) == []
    assert doc_svc.get_document(ws_alice.id, alice_doc.id, user_id=bob.id) is None
    with pytest.raises(DocumentValidationError):
        doc_svc.resolve_document_path(alice_doc, user_id=bob.id)
    assert doc_svc.delete_document(ws_alice.id, alice_doc.id, user_id=bob.id) is False

    # ChromaDB search returns 0 matches for Bob
    assert search_svc.search(ws_alice.id, "Project Apollo", user_id=bob.id).matches == []
    # Alice retains full access
    assert len(search_svc.search(ws_alice.id, "Project Apollo", user_id=alice.id).matches) == 1
