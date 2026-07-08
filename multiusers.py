"""멀티유저/멀티세션 RAG 챗봇 — Supabase user 테이블 기반 인증 + 세션 저장."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 10
VECTOR_SEARCH_K = 10
PBKDF2_ITERATIONS = 100_000
CHATBOT_TITLE = "숭실대학교 RAG 챗봇"


# ---------------------------------------------------------------------------
# Config (st.secrets → .env)
# ---------------------------------------------------------------------------
def get_config_value(key: str) -> str:
    """Streamlit secrets 우선, 없으면 환경변수에서 값을 읽습니다."""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, "").strip()


def _missing_keys() -> list[str]:
    keys: list[str] = []
    for name in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        if not get_config_value(name):
            keys.append(name)
    return keys


# ---------------------------------------------------------------------------
# Logging (Streamlit Cloud 쓰기 권한 대응)
# ---------------------------------------------------------------------------
def _setup_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    candidates = [
        LOG_DIR,
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            log_path = candidate / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            root.addHandler(fh)
            break
        except (PermissionError, OSError):
            continue

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""

TITLE_SYSTEM = (
    "다음 첫 번째 사용자 질문과 답변을 바탕으로, 대화 세션 제목을 한국어로 15자 이내로 "
    "한 줄만 작성하세요. 따옴표나 설명 없이 제목만 출력하세요."
)


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Password (PBKDF2-SHA256)
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split("$", 1)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return secrets.compare_digest(digest.hex(), expected)


# ---------------------------------------------------------------------------
# Supabase client & LLM
# ---------------------------------------------------------------------------
def get_supabase_client() -> Client | None:
    url = get_config_value("SUPABASE_URL")
    key = get_config_value("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    try:
        return create_client(url, key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase 클라이언트 생성 실패: %s", exc)
        return None


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    key = get_config_value("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return ChatOpenAI(model=MODEL_NAME, temperature=temperature, api_key=key)


def get_embeddings() -> OpenAIEmbeddings:
    key = get_config_value("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return OpenAIEmbeddings(api_key=key)


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""

    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _generate_session_title(llm: ChatOpenAI, first_q: str, first_a: str) -> str:
    prompt = (
        f"{TITLE_SYSTEM}\n\n"
        f"[사용자 질문]\n{first_q[:500]}\n\n"
        f"[답변]\n{first_a[:800]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = remove_separators(str(getattr(out, "content", "") or "")).strip()
        if title:
            return title[:50]
    except Exception as exc:  # noqa: BLE001
        logger.warning("세션 제목 생성 실패: %s", exc)
    return "새 세션"


def _first_qa_pair(messages: list[dict[str, str]]) -> tuple[str, str] | None:
    user_q = ""
    for m in messages:
        if m.get("role") == "user" and not user_q:
            user_q = (m.get("content") or "").strip()
        elif m.get("role") == "assistant" and user_q:
            ans = (m.get("content") or "").strip()
            if ans:
                return user_q, ans
    return None


# ---------------------------------------------------------------------------
# Auth (user 테이블)
# ---------------------------------------------------------------------------
def register_user(client: Client, login_id: str, password: str) -> tuple[bool, str, str | None]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요.", None
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다.", None

    existing = client.table("user").select("id").eq("login_id", login_id).execute()
    if existing.data:
        return False, "이미 사용 중인 아이디입니다.", None

    user_id = str(uuid.uuid4())
    row = {
        "id": user_id,
        "login_id": login_id,
        "password_hash": hash_password(password),
    }
    client.table("user").insert(row).execute()
    return True, "회원가입이 완료되었습니다.", user_id


def login_user(client: Client, login_id: str, password: str) -> tuple[bool, str, str | None]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요.", None

    resp = (
        client.table("user")
        .select("id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다.", None

    row = rows[0]
    if not verify_password(password, row["password_hash"]):
        return False, "아이디 또는 비밀번호가 올바르지 않습니다.", None

    return True, "로그인되었습니다.", row["id"]


def _set_logged_in(user_id: str, login_id: str) -> None:
    st.session_state.logged_in = True
    st.session_state.user_id = user_id
    st.session_state.login_id = login_id
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = None
    st.session_state.selected_session_id = None
    st.session_state.last_loaded_session_id = None
    st.session_state.session_list = []
    st.session_state.show_vectordb = False


def _logout() -> None:
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.login_id = None
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = None
    st.session_state.selected_session_id = None
    st.session_state.last_loaded_session_id = None
    st.session_state.session_list = []
    st.session_state.show_vectordb = False


# ---------------------------------------------------------------------------
# Supabase session / vector helpers (user_id 필터)
# ---------------------------------------------------------------------------
def fetch_session_list(client: Client, user_id: str) -> list[dict[str, Any]]:
    resp = (
        client.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return resp.data or []


def fetch_session_messages(client: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    resp = (
        client.table("chat_messages")
        .select("role, content, message_order")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("message_order")
        .execute()
    )
    rows = resp.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def fetch_session_file_names(client: Client, user_id: str, session_id: str) -> list[str]:
    resp = (
        client.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({r["file_name"] for r in (resp.data or []) if r.get("file_name")})
    return names


def _upsert_messages(
    client: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    client.table("chat_messages").delete().eq("user_id", user_id).eq("session_id", session_id).execute()
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": m["role"],
            "content": m["content"],
            "message_order": idx,
        }
        for idx, m in enumerate(messages)
    ]
    client.table("chat_messages").insert(rows).execute()


def _copy_vectors(client: Client, user_id: str, src_session_id: str, dst_session_id: str) -> None:
    resp = (
        client.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("user_id", user_id)
        .eq("session_id", src_session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(
            {
                "user_id": user_id,
                "session_id": dst_session_id,
                "file_name": row["file_name"],
                "content": row["content"],
                "metadata": row.get("metadata") or {},
                "embedding": row["embedding"],
            }
        )
        if len(batch) >= EMBEDDING_BATCH_SIZE:
            client.table("vector_documents").insert(batch).execute()
            batch = []
    if batch:
        client.table("vector_documents").insert(batch).execute()


def save_session_to_db(
    client: Client,
    *,
    user_id: str,
    messages: list[dict[str, str]],
    processed_names: list[str],
    session_id: str | None,
    force_insert: bool = False,
) -> str:
    llm = get_llm(temperature=0.3)
    pair = _first_qa_pair(messages)
    if pair:
        title = _generate_session_title(llm, pair[0], pair[1])
    elif processed_names:
        title = f"PDF: {processed_names[0][:30]}"
    else:
        title = "새 세션"

    now = datetime.now(timezone.utc).isoformat()

    if session_id and not force_insert:
        client.table("chat_sessions").update({"title": title, "updated_at": now}).eq(
            "id", session_id
        ).eq("user_id", user_id).execute()
        _upsert_messages(client, user_id, session_id, messages)
        return session_id

    new_id = str(uuid.uuid4())
    client.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
    ).execute()
    _upsert_messages(client, user_id, new_id, messages)

    if session_id and force_insert:
        _copy_vectors(client, user_id, session_id, new_id)
    return new_id


def store_pdf_vectors(
    client: Client,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
) -> list[str]:
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed: list[str] = []

    for uf in uploaded_files:
        file_name = uf.name
        suffix = Path(file_name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        for doc in docs:
            doc.metadata["file_name"] = file_name

        splits = splitter.split_documents(docs)
        if not splits:
            continue

        batch_rows: list[dict[str, Any]] = []
        for i in range(0, len(splits), EMBEDDING_BATCH_SIZE):
            chunk_batch = splits[i : i + EMBEDDING_BATCH_SIZE]
            texts = [c.page_content for c in chunk_batch]
            vectors = embeddings.embed_documents(texts)
            for chunk, vec in zip(chunk_batch, vectors):
                batch_rows.append(
                    {
                        "user_id": user_id,
                        "session_id": session_id,
                        "file_name": file_name,
                        "content": chunk.page_content,
                        "metadata": chunk.metadata,
                        "embedding": vec,
                    }
                )
            if len(batch_rows) >= EMBEDDING_BATCH_SIZE:
                client.table("vector_documents").insert(batch_rows).execute()
                batch_rows = []

        if batch_rows:
            client.table("vector_documents").insert(batch_rows).execute()

        processed.append(file_name)

    return processed


def retrieve_documents_rpc(
    client: Client,
    user_id: str,
    session_id: str,
    query: str,
    k: int = VECTOR_SEARCH_K,
) -> list[Document]:
    embeddings = get_embeddings()
    query_vec = embeddings.embed_query(query)

    try:
        resp = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_vec,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        rows = resp.data or []
        return [
            Document(
                page_content=row["content"],
                metadata={
                    "file_name": row.get("file_name", ""),
                    "session_id": row.get("session_id", ""),
                    **(row.get("metadata") or {}),
                },
            )
            for row in rows
        ]
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC 검색 실패, 대체 방법 시도: %s", exc)
        return _retrieve_documents_fallback(client, user_id, session_id, query, k)


def _retrieve_documents_fallback(
    client: Client,
    user_id: str,
    session_id: str,
    query: str,
    k: int,
) -> list[Document]:
    resp = (
        client.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return []

    embeddings = get_embeddings()
    q_vec = embeddings.embed_query(query)

    def cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    scored = []
    for row in rows:
        emb = row.get("embedding")
        if isinstance(emb, str):
            emb = [float(x) for x in emb.strip("[]").split(",") if x.strip()]
        if not emb:
            continue
        scored.append((cosine(q_vec, emb), row))
    scored.sort(key=lambda x: x[0], reverse=True)

    docs: list[Document] = []
    for _, row in scored[:k]:
        docs.append(
            Document(
                page_content=row["content"],
                metadata={"file_name": row.get("file_name", ""), **(row.get("metadata") or {})},
            )
        )
    return docs


def load_session_into_state(client: Client, user_id: str, session_id: str) -> None:
    messages = fetch_session_messages(client, user_id, session_id)
    file_names = fetch_session_file_names(client, user_id, session_id)
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages.copy()
    st.session_state.current_session_id = session_id
    st.session_state.processed_names = file_names
    st.session_state.selected_session_id = session_id


def delete_session_from_db(client: Client, user_id: str, session_id: str) -> None:
    client.table("chat_sessions").delete().eq("id", session_id).eq("user_id", user_id).execute()


def _ensure_session_for_vectors(client: Client, user_id: str) -> str:
    sid = st.session_state.current_session_id
    if sid:
        return sid
    new_sid = save_session_to_db(
        client,
        user_id=user_id,
        messages=st.session_state.chat_history,
        processed_names=st.session_state.processed_names,
        session_id=None,
        force_insert=True,
    )
    st.session_state.current_session_id = new_sid
    st.session_state.session_list = fetch_session_list(client, user_id)
    return new_sid


def _auto_save_session(client: Client, user_id: str) -> None:
    sid = st.session_state.current_session_id
    new_sid = save_session_to_db(
        client,
        user_id=user_id,
        messages=st.session_state.chat_history,
        processed_names=st.session_state.processed_names,
        session_id=sid,
        force_insert=not bool(sid),
    )
    st.session_state.current_session_id = new_sid
    st.session_state.session_list = fetch_session_list(client, user_id)
    if new_sid:
        st.session_state.selected_session_id = new_sid


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults: dict[str, Any] = {
        "logged_in": False,
        "user_id": None,
        "login_id": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": None,
        "selected_session_id": None,
        "session_list": [],
        "last_loaded_session_id": None,
        "show_vectordb": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_styles() -> None:
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def _render_auth_screen(client: Client | None, missing: list[str]) -> None:
    _render_styles()

    if missing:
        st.error(
            "다음 설정 키가 누락되었습니다 (Streamlit Secrets 또는 `.env`): "
            + ", ".join(missing)
        )

    _, center, _ = st.columns([1, 2, 1])
    with center:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=160)
        else:
            st.markdown("### 📚")

        st.markdown(
            f"""
<h2 style="text-align:center; margin-top:0.5rem;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h2>
<p style="text-align:center; color:#666;">로그인 또는 회원가입 후 이용해 주세요.</p>
""",
            unsafe_allow_html=True,
        )

        if client is None:
            st.warning("Supabase 연결을 확인해 주세요.")
            return

        tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

        with tab_login:
            login_id = st.text_input("아이디", key="auth_login_id")
            password = st.text_input("비밀번호", type="password", key="auth_login_pw")
            if st.button("로그인", use_container_width=True, key="btn_login"):
                ok, msg, uid = login_user(client, login_id, password)
                if ok and uid:
                    _set_logged_in(uid, login_id.strip())
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with tab_signup:
            signup_id = st.text_input("아이디", key="auth_signup_id")
            signup_pw = st.text_input("비밀번호", type="password", key="auth_signup_pw")
            signup_pw2 = st.text_input("비밀번호 확인", type="password", key="auth_signup_pw2")
            if st.button("회원가입", use_container_width=True, key="btn_signup"):
                if signup_pw != signup_pw2:
                    st.error("비밀번호가 일치하지 않습니다.")
                else:
                    ok, msg, uid = register_user(client, signup_id, signup_pw)
                    if ok and uid:
                        _set_logged_in(uid, signup_id.strip())
                        st.success("회원가입 완료! 대시보드로 이동합니다.")
                        st.rerun()
                    else:
                        st.error(msg)


def _render_sidebar(client: Client, user_id: str) -> None:
    with st.sidebar:
        st.markdown(f"**로그인:** `{st.session_state.login_id}`")
        if st.button("로그아웃", use_container_width=True):
            _logout()
            st.rerun()

        st.divider()
        st.markdown(f"**LLM 모델:** `{MODEL_NAME}`")

        if not st.session_state.session_list:
            st.session_state.session_list = fetch_session_list(client, user_id)

        sessions = st.session_state.session_list
        options: list[str] = ["— 세션 선택 —"]
        id_map: dict[str, str] = {}
        for s in sessions:
            label = f"{s.get('title', '제목 없음')} ({str(s['id'])[:8]}…)"
            options.append(label)
            id_map[label] = s["id"]

        prev_selected = st.session_state.selected_session_id
        default_idx = 0
        if prev_selected:
            for i, label in enumerate(options):
                if label in id_map and id_map[label] == prev_selected:
                    default_idx = i
                    break

        chosen_label = st.selectbox("세션 목록", options, index=default_idx, key="session_selectbox")
        chosen_id = id_map.get(chosen_label)

        if chosen_id and chosen_id != st.session_state.last_loaded_session_id:
            load_session_into_state(client, user_id, chosen_id)
            st.session_state.last_loaded_session_id = chosen_id
            st.rerun()

        col1, col2 = st.columns(2)
        with col1:
            if st.button("세션저장", use_container_width=True):
                if not st.session_state.chat_history and not st.session_state.processed_names:
                    st.warning("저장할 대화나 문서가 없습니다.")
                else:
                    src = st.session_state.current_session_id
                    new_sid = save_session_to_db(
                        client,
                        user_id=user_id,
                        messages=st.session_state.chat_history,
                        processed_names=st.session_state.processed_names,
                        session_id=src,
                        force_insert=True,
                    )
                    st.session_state.current_session_id = new_sid
                    st.session_state.selected_session_id = new_sid
                    st.session_state.last_loaded_session_id = new_sid
                    st.session_state.session_list = fetch_session_list(client, user_id)
                    st.success("세션이 저장되었습니다.")
                    st.rerun()

        with col2:
            if st.button("세션로드", use_container_width=True):
                if not chosen_id:
                    st.warning("로드할 세션을 선택하세요.")
                else:
                    load_session_into_state(client, user_id, chosen_id)
                    st.session_state.last_loaded_session_id = chosen_id
                    st.success("세션을 불러왔습니다.")
                    st.rerun()

        col3, col4 = st.columns(2)
        with col3:
            if st.button("세션삭제", use_container_width=True):
                target = chosen_id or st.session_state.current_session_id
                if not target:
                    st.warning("삭제할 세션이 없습니다.")
                else:
                    delete_session_from_db(client, user_id, target)
                    st.session_state.session_list = fetch_session_list(client, user_id)
                    if st.session_state.current_session_id == target:
                        st.session_state.chat_history = []
                        st.session_state.conversation_memory = []
                        st.session_state.processed_names = []
                        st.session_state.current_session_id = None
                        st.session_state.selected_session_id = None
                        st.session_state.last_loaded_session_id = None
                    st.success("세션이 삭제되었습니다.")
                    st.rerun()

        with col4:
            if st.button("화면초기화", use_container_width=True):
                st.session_state.chat_history = []
                st.session_state.conversation_memory = []
                st.session_state.processed_names = []
                st.session_state.current_session_id = None
                st.session_state.selected_session_id = None
                st.session_state.last_loaded_session_id = None
                st.session_state.show_vectordb = False
                st.rerun()

        if st.button("vectordb", use_container_width=True):
            st.session_state.show_vectordb = not st.session_state.show_vectordb

        if st.session_state.show_vectordb:
            sid = st.session_state.current_session_id
            if sid:
                names = fetch_session_file_names(client, user_id, sid)
                if names:
                    st.markdown("**Vector DB 파일 목록**")
                    for n in names:
                        st.text(f"• {n}")
                else:
                    st.info("현재 세션에 저장된 벡터 문서가 없습니다.")
            else:
                st.info("활성 세션이 없습니다. PDF를 처리하거나 세션을 로드하세요.")

        st.divider()
        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    sid = _ensure_session_for_vectors(client, user_id)
                    new_names = store_pdf_vectors(client, user_id, sid, list(uploads))
                    existing = set(st.session_state.processed_names)
                    for n in new_names:
                        existing.add(n)
                    st.session_state.processed_names = sorted(existing)
                    _auto_save_session(client, user_id)
                    st.success("PDF 처리 및 자동 저장이 완료되었습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        sid = st.session_state.current_session_id
        mem_count = len(st.session_state.conversation_memory)
        file_count = len(st.session_state.processed_names)
        settings_text = (
            f"모델: {MODEL_NAME}\n"
            f"사용자: {st.session_state.login_id}\n"
            f"현재 세션: {str(sid)[:8] + '…' if sid else '없음'}\n"
            f"처리된 PDF: {file_count}개\n"
            f"대화 메시지: {mem_count}개"
        )
        st.text(settings_text)


def _render_dashboard(client: Client, user_id: str, missing: list[str]) -> None:
    _render_styles()
    _render_header()

    if missing:
        st.error(
            "다음 설정 키가 누락되었습니다 (Streamlit Secrets 또는 `.env`): "
            + ", ".join(missing)
        )

    _render_sidebar(client, user_id)

    if not st.session_state.chat_history:
        st.markdown(
            f"""
### 환영합니다, **{st.session_state.login_id}**님!

{CHATBOT_TITLE}에 오신 것을 환영합니다. 사이드바에서 PDF를 업로드하거나 질문을 입력해 보세요.
"""
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    if missing:
        st.warning("API 키 또는 Supabase 연결을 확인한 뒤 다시 시도하세요.")
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            sid = st.session_state.current_session_id
            has_vectors = bool(sid and fetch_session_file_names(client, user_id, sid))

            if has_vectors and sid:
                llm = get_llm()
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                docs = retrieve_documents_rpc(client, user_id, sid, user_input)
                context = "\n\n".join(d.page_content for d in docs)
                messages = _build_rag_messages(user_input, context, mem_txt)
                acc = ""
                for chunk in llm.stream(messages):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)
            else:
                llm = get_llm()
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                msgs = [SystemMessage(content=sys), HumanMessage(content=user_input)]
                acc = ""
                for chunk in llm.stream(msgs):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)

            if not full_answer.lstrip().startswith("# 오류"):
                follow = _generate_followup_section(llm, user_input, full_answer)
                if follow:
                    full_answer += follow
                    placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
    st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    try:
        _auto_save_session(client, user_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("자동 저장 실패: %s", exc)


def main() -> None:
    st.set_page_config(
        page_title=CHATBOT_TITLE,
        page_icon="📚",
        layout="wide",
    )
    _init_session()

    missing = _missing_keys()
    client = get_supabase_client()

    if not st.session_state.logged_in or not st.session_state.user_id:
        _render_auth_screen(client, missing)
        return

    if client is None:
        _logout()
        st.error("Supabase 연결에 실패했습니다. 설정을 확인한 뒤 다시 로그인해 주세요.")
        return

    _render_dashboard(client, st.session_state.user_id, missing)


if __name__ == "__main__":
    main()
