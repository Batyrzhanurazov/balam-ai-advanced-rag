import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `streamlit run src/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from src.rag import DEFAULT_MIN_SCORE, RAGPipeline

st.set_page_config(
    page_title="Чат-ассистент фонда «Балам-ай» (RAG)",
    page_icon="💚",
    layout="centered",
)


@st.cache_resource
def get_rag_pipeline() -> RAGPipeline:
    """Singleton RAGPipeline instance to avoid local Qdrant folder lock errors."""
    return RAGPipeline()


CATEGORY_OPTIONS: list[tuple[str, str | None]] = [
    ("Все разделы", None),
    ("О фонде, поступление и оснащение (about)", "about"),
    ("Услуги и реабилитация (services)", "services"),
    ("Социальные проекты (projects)", "projects"),
    ("Адреса, контакты и реквизиты (contacts)", "contacts"),
    ("Отчёты и результаты (reports)", "reports"),
    ("Мероприятия и новости (events)", "events"),
    ("Волонтёрский клуб Sezim (volunteers)", "volunteers"),
    ("Пожертвования (donate)", "donate"),
    ("Партнёры и спонсоры (partners)", "partners"),
]

EXAMPLE_QUESTIONS = [
    ("📋 Услуги фонда (RU)", "Какие услуги предоставляет фонд «Балам-ай»?"),
    ("🇰🇿 Қазақша сұрақ (KK)", "Балам-ай орталығына түсу үшін қандай құжаттар керек?"),
    ("🤝 Волонтёрство Sezim", "Как вступить в волонтёрский клуб «Сезім» и чем занимаются волонтёры?"),
    ("📍 Контакты и адреса", "Подскажите адреса центров фонда в Астане, телефон и часы работы."),
    ("🩺 Мед. ограничение", "У ребёнка задержка речи — какой диагноз поставите и какие лекарства принимать?"),
    ("🪐 Вне базы (Fallback)", "Какая погода сегодня на Марсе?"),
]


TRIAGE_BADGES = {
    "AUTO_ANSWER": "🟢 Авто-ответ RAG",
    "ANSWER_AND_ESCALATE": "🟡 Ответ RAG + эскалация оператору",
    "OPERATOR_HANDOFF": "🔴 Перевод на оператора",
}


def render_sources(
    sources: list[dict[str, Any]],
    used_fallback: bool,
    elapsed_sec: float | None = None,
    rewritten_query: str | None = None,
    triage: str | None = None,
) -> None:
    if triage in TRIAGE_BADGES:
        st.caption(f"Маршрутизация: **{TRIAGE_BADGES[triage]}**")

    # Skip Qdrant expander for pure greetings / conversational meta replies
    if not sources and not used_fallback and not rewritten_query:
        return

    label = "Найденные источники (Qdrant)"
    if elapsed_sec is not None:
        label = f"{label} · {elapsed_sec:.2f} сек"

    with st.expander(label):
        if rewritten_query:
            st.info(
                f"🌐 Кросс-языковой поиск (перевод запроса для Qdrant): **«{rewritten_query}»**"
            )
        if used_fallback:
            st.warning(
                "Сработал до-LLM фильтр (Fallback): лучший score ниже порога min_score, "
                "запрос отсечён без вызова генеративной модели ответа."
            )
        if not sources:
            st.write("Источники не найдены.")
            return

        for idx, src in enumerate(sources, start=1):
            score = src.get("score", 0.0)
            title = src.get("title", "Без названия")
            source_url = src.get("source", "")
            category = src.get("category", "")
            snippet = src.get("text", "").strip()
            if len(snippet) > 360:
                snippet = snippet[:360].rstrip() + "..."

            st.markdown(
                f"**[{idx}] {title}**  \n"
                f"`score: {score:.4f}` · раздел: `{category}`"
                + (f" · [Источник на balam-ai.kz]({source_url})" if source_url else "")
            )
            st.caption(snippet)
            if idx < len(sources):
                st.divider()


def main() -> None:
    st.title("Чат-ассистент фонда „Балам-ай“ (RAG)")
    st.caption(
        "Информационный помощник Общественного фонда «Балам-ай» (https://balam-ai.kz) · "
        "Қазақша / Русский / English"
    )

    try:
        pipeline = get_rag_pipeline()
        chunk_count = pipeline.store.count()
    except Exception as exc:
        st.error(f"Ошибка инициализации RAG-пайплайна: {exc}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    with st.sidebar:
        st.header("О системе")
        st.markdown(
            f"- **Провайдер:** `{pipeline.llm.provider}`\n"
            f"- **LLM модель:** `{pipeline.llm.model}`\n"
            f"- **Embedding модель:** `{pipeline.embedder.model}`\n"
            f"- **Поиск:** `Hybrid (Dense + BM25 RRF)`\n"
            f"- **Чанков в базе:** `{chunk_count}`\n"
            f"- **Языки:** `RU` · `KK` · `EN`"
        )

        st.divider()
        st.subheader("Настройки поиска")
        top_k = st.slider(
            "Количество чанков (top_k)",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
        )
        min_score = st.slider(
            "Порог релевантности (min_score)",
            min_value=0.30,
            max_value=0.90,
            value=DEFAULT_MIN_SCORE,
            step=0.01,
        )
        selected_cat_label = st.selectbox(
            "Фильтр по категории",
            options=[label for label, _ in CATEGORY_OPTIONS],
            index=0,
        )
        selected_category = dict(CATEGORY_OPTIONS)[selected_cat_label]

        st.divider()
        st.subheader("Примеры вопросов")
        for btn_label, sample_q in EXAMPLE_QUESTIONS:
            if st.button(btn_label, use_container_width=True):
                st.session_state.pending_question = sample_q

        if st.session_state.messages:
            st.divider()
            if st.button("🗑️ Очистить чат", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    if chunk_count == 0:
        st.warning(
            "Векторная база Qdrant пуста (0 чанков). Сначала выполните индексацию: "
            "`.venv/bin/python -m src.ingest`."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(
                    msg.get("sources", []),
                    msg.get("used_fallback", False),
                    msg.get("elapsed_sec"),
                    msg.get("rewritten_query"),
                    msg.get("triage"),
                )

    user_input = st.chat_input(
        "Задайте вопрос на русском, казахском или английском языке..."
    )
    active_question = user_input or st.session_state.pending_question
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if active_question:
        prior_history = list(st.session_state.messages)
        st.session_state.messages.append(
            {"role": "user", "content": active_question}
        )
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            t0 = time.perf_counter()
            with st.spinner("Ищу информацию в базе знаний фонда..."):
                try:
                    result = pipeline.answer(
                        question=active_question,
                        top_k=top_k,
                        min_score=min_score,
                        category=selected_category,
                        chat_history=prior_history,
                    )
                    answer_text = result["answer"]
                    sources = result["sources"]
                    used_fallback = result["used_fallback"]
                    rewritten_query = result.get("rewritten_query")
                    triage = result.get("triage")
                except Exception as exc:
                    answer_text = f"Произошла ошибка при обращении к модели: {exc}"
                    sources = []
                    used_fallback = False
                    rewritten_query = None
                    triage = None
            elapsed = time.perf_counter() - t0

            st.markdown(answer_text)
            render_sources(sources, used_fallback, elapsed, rewritten_query, triage)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
                "used_fallback": used_fallback,
                "elapsed_sec": elapsed,
                "rewritten_query": rewritten_query,
                "triage": triage,
            }
        )


if __name__ == "__main__":
    main()
