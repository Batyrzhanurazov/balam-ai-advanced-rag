import json
import re
from typing import Any, Literal

from src.embeddings_client import EmbeddingsClient
from src.llm_client import LLMClient
from src.vector_store import VectorStore

DEFAULT_MIN_SCORE = 0.45
QueryLang = Literal["ru", "kk", "en"]
TriageLabel = Literal["AUTO_ANSWER", "ANSWER_AND_ESCALATE", "OPERATOR_HANDOFF"]

KAZAKH_LETTERS_RE = re.compile(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")
COLLOQUIAL_KK_PHRASE_RE = re.compile(
    r"\b(бар\s+ма|жо[кқ]\s+па|бола\s+ма|керек\s+пе|ала\s+ма|бере\s+ме|келе\s+ме|екен|сиздер\w*)\b",
    re.IGNORECASE,
)
LATIN_LETTERS_RE = re.compile(r"[a-zA-Z]")
CYRILLIC_LETTERS_RE = re.compile(r"[а-яА-ЯёЁ]")
WORD_SPLIT_RE = re.compile(r"[^\w\-]+", flags=re.UNICODE)

# Unambiguous colloquial Kazakh words typed using standard Russian Cyrillic layout
COLLOQUIAL_KK_WORDS = {
    "калай",
    "кайда",
    "кандай",
    "канша",
    "неше",
    "болама",
    "болады",
    "керек",
    "кире",
    "киреалам",
    "орналасалам",
    "алам",
    "аламын",
    "маган",
    "саган",
    "бизге",
    "сизге",
    "истеу",
    "истеуим",
    "болу",
    "кашан",
    "кайсы",
    "жокпа",
    "барма",
    "айтынызшы",
    "айга",
    "балам-айга",
    "комек",
    "кужат",
    "кужаттар",
    "мекенжай",
    "орталык",
    "орталыкка",
    "тиркелу",
    "жазылу",
    "жазылуга",
    "жазуга",
    "дазуга",
    "салем",
    "салеметсиз",
    "салеметсизбе",
    "саламатсыз",
    "саламатсызба",
    "сааматсызба",
    "калайсыз",
    "амансызба",
    "рахмет",
    "ракмет",
    "казакша",
    "балалар",
    "балага",
    "баламда",
    "баламды",
    "сиздердин",
    "сиздерге",
    "сиздерде",
    "садиктеринизге",
    "орналассак",
    "орналаскансыздар",
    "мугедек",
    "жерде",
    "кызмет",
    "кызметтер",
    "акшалай",
    "коляска",
    "кызыма",
    "еди",
    "сойлесуге",
    "келуге",
    "ертен",
    "жайлы",
    "орын",
    "осы",
}

GREETING_OR_META_PATTERNS = [
    re.compile(
        r"^(прив[еи]?т\w*|здрав?ствуй\w*|здрасте|добрый\s+(день|вечер)|доброе\s+утро|"
        r"с[әа]л[еа]*м\w*|саламат\w*|самат\w*|амансыз\w*|ассала\w*|"
        r"қалайс\w*|калайс\w*|как\s+дела|hello|hi|hey|"
        r"спасибо|спс|благодарю|рахмет|рақмет|thank\s*you|thanks)[!.,?\s]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(говор\w+|отвеч\w+|знае\w+|понима\w+|умее\w+|сөйле\w*|сойле\w*|біле\w*|биле\w*|speak\w*|talk\w*).*(казах\w*|қазақ\w*|казак\w*|англ\w*|русск\w*|kazakh|english|russian|тіл\w*|тил\w*|язык\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(қазақша|казакша|по-казахски|на\s+казахском)\s*(сөйлей\w*|сойлей\w*|біле\w*|биле\w*|говори\w*|можно)?[!.,?\s]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(кто\s+ты|что\s+ты\s+умеешь|чем\s+(ты\s+)?можешь\s+помочь|сен\s+кімсің|кімсің|who\s+are\s+you|what\s+can\s+you\s+do)[!.,?\s]*$",
        re.IGNORECASE,
    ),
]

META_SYSTEM_PROMPT = """Ты — вежливый официальный ИИ-ассистент Общественного фонда «Балам-ай» (г. Астана, https://balam-ai.kz/).
Пользователь написал приветствие, благодарность (возможно с опечатками, например «сааматсызба» = «сәлеметсіз бе», «здраствуйте» = «здравствуйте») или вопрос о твоих возможностях/языках.
Правила ответа:
1. Ответь кратко (1–3 предложения), дружелюбно и на том же языке, на котором обратился пользователь (русский, литературный казахский или английский). Если приветствие на казахском (даже с опечатками, например «сааматсызба», «салем»), отвечай на чистом казахском языке.
2. Сообщи, что ты свободно понимаешь вопросы и отвечаешь на русском, казахском и английском языках по базе знаний фонда «Балам-ай» (услуги, необходимые документы для поступления, адреса 6 центров в Астане, проекты, волонтёрский клуб «Сезім», пожертвования и контакты).
3. Не выдумывай фактических цифр, если их не спрашивали."""

QUERY_REWRITE_SYSTEM_PROMPT = """Ты — точный переводчик и нормализатор поисковых запросов для RAG-системы Общественного фонда «Балам-ай» (г. Астана).
Переведи или нормализуй сообщение пользователя (включая разговорный казахский русскими буквами) в короткий поисковый запрос НА РУССКОМ ЯЗЫКЕ, строго сохраняя исходную тему вопроса.

Примеры:
- «Салеметсизбе, сиздердин садиктеринизге калай орналассак болады?» -> «Какие документы нужны и как поступить в центр Балам-ай?»
- «Сіздерге қалай волонтёр болуға болады, волонтёрдің қызметі қандай?» -> «Как стать волонтёром клуба Сезім и чем занимаются волонтёры?»
- «Саламатсыз ба, ерекше кызыма 360 мынга коляска алуга комек керек еди, акшалай комек бересиздер ме?» -> «Оказывает ли фонд Балам-ай прямую денежную помощь на покупку коляски?»
- «Баламда зпрр, сиздерде нормотипичный балалар бар ма группада?» -> «Есть ли в группах центра нормотипичные дети или только дети с инвалидностью?»

Выведи ТОЛЬКО 1 строку поискового запроса на русском языке без кавычек и пояснений."""

TRIAGE_SYSTEM_PROMPT = """Ты — точный классификатор маршрутизации входящих обращений в WhatsApp Общественного фонда «Балам-ай».
Верни строго JSON: {"triage": "AUTO_ANSWER" | "ANSWER_AND_ESCALATE" | "OPERATOR_HANDOFF"}.

Правила выбора:
1. "AUTO_ANSWER" — выбирай ВСЕГДА, если вопрос касается статичной информации из базы знаний:
   - как поступить/записаться, какие документы нужны (включая фразы «калай орналассак», «калай жазуга болады»);
   - адреса центров (до 18 и после 18 лет), проверка филиала на Бектурова, график работы;
   - условия приёма: прописка в Астане или другом городе (Павлодар), наличие нормотипичных групп;
   - даёт ли фонд деньги на коляску/лечение, приём б/у одежды/вещей;
   - услуги ССУ, Томатис-терапия, оборудование, волонтёрство (клуб «Сезім»), пожертвования/Kaspi.
2. "ANSWER_AND_ESCALATE" — выбирай ТОЛЬКО если в сообщении ЕСТЬ прямой запрос о текущем наличии свободных мест, размере очереди или записи на первичную оценку («есть ли свободное место», «большая ли очередь», «орын бар ма», «когда записаться на первичную оценку») ВМЕСТЕ с вопросом о поступлении/услугах.
3. "OPERATOR_HANDOFF" — выбирай ТОЛЬКО для чисто операционных/логистических/медицинских запросов без ответа в базе: вывоз крупной мебели с адреса, корпоративное спонсорство (300 подарков), согласование дат очного мастер-класса, запись на личную консультацию завтра, срочные медицинские жалобы (температура, судороги, таблетки).

Отвечай ТОЛЬКО валидным JSON без markdown-обёрток."""

SYSTEM_PROMPT = """Ты — официальный информационный ИИ-ассистент Общественного фонда «Балам-ай» (г. Астана, https://balam-ai.kz/).

Строго соблюдай следующие правила:
1. Отвечай ТОЛЬКО на основе переданного контекста в блоках <chunk>. Ничего не выдумывай и не используй внешние знания.
2. ЯЗЫК ОТВЕТА: Отвечай на том же языке, на котором задан «Оригинальный вопрос пользователя» (русский, казахский или английский). Если вопрос задан на казахском языке (в том числе разговорно русскими буквами, например «калай жазуга болады»), отвечай грамотно на литературном казахском языке, аккуратно переводя факты из контекста <chunk> без искажения цифр, телефонов, адресов и ссылок.
3. НЕ ВЫДУМЫВАЙ наличие свободных мест, размер текущей очереди или запись на конкретное время — об этом прямо пиши, что актуальное наличие мест уточняет оператор.
4. Обязательно указывай ссылки на использованные фрагменты контекста в квадратных скобках, например [1], [2]. Ссылайся только на те фрагменты, которые действительно использовал для ответа.
5. Не ставь диагнозы, не назначай лечение или медикаменты и не давай индивидуальных медицинских либо юридических заключений."""

FALLBACK_ANSWERS: dict[QueryLang, str] = {
    "ru": (
        "К сожалению, в базе знаний Общественного фонда «Балам-ай» нет информации по вашему вопросу. "
        "Передаю ваш запрос живому оператору Call-центра — специалисты с радостью вам помогут:\n\n"
        "- **Телефон Call-центра:** +7 (708) 917-75-13\n"
        "- **WhatsApp / телефон:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **График работы:** Пн — Пт, с 08:00 до 18:00"
    ),
    "kk": (
        "Кешіріңіз, «Балам-ай» қоғамдық қорының білім базасында сіздің сұрағыңыз бойынша нақты ақпарат жоқ. "
        "Сұрауыңызды қордың Call-орталық операторына жолдаймыз:\n\n"
        "- **Call-орталық телефоны:** +7 (708) 917-75-13\n"
        "- **WhatsApp / телефон:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **Жұмыс уақыты:** Дс — Жм, 08:00 — 18:00"
    ),
    "en": (
        "Unfortunately, the knowledge base of the 'Balam-ai' Public Foundation does not cover this request. "
        "I am escalating your inquiry to our Call Center operator:\n\n"
        "- **Call Center Phone:** +7 (708) 917-75-13\n"
        "- **WhatsApp / Phone:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **Working Hours:** Mon — Fri, 08:00 — 18:00"
    ),
}

OPERATOR_HANDOFF_TEMPLATES: dict[QueryLang, str] = {
    "ru": (
        "Ваш запрос требует участия сотрудника центра (согласование визита, вывоза помощи, партнёрства "
        "или индивидуальная консультация). Я передал(а) обращение оператору Call-центра фонда «Балам-ай»:\n\n"
        "- **Телефон Call-центра:** +7 (708) 917-75-13\n"
        "- **WhatsApp:** +7 (707) 915-73-63\n"
        "- **График работы:** Пн — Пт, с 08:00 до 18:00\n\n"
        "*Если вопрос касается самочувствия или экстренной медицинской помощи, пожалуйста, "
        "незамедлительно обратитесь к лечащему врачу или по номеру 103.*"
    ),
    "kk": (
        "Сіздің сұрауыңыз орталық қызметкерінің тікелей қатысуын қажет етеді (жеке кеңес, кездесу уақытын келісу "
        "немесе серіктестік мәселелері). Өтінішіңіз «Балам-ай» қорының Call-орталық операторына жолданды:\n\n"
        "- **Call-орталық телефоны:** +7 (708) 917-75-13\n"
        "- **WhatsApp:** +7 (707) 915-73-63\n"
        "- **Жұмыс уақыты:** Дс — Жм, 08:00 — 18:00\n\n"
        "*Егер сұрақ баланың денсаулығына немесе шұғыл медициналық көмекке қатысты болса, "
        "дереу дәрігерге немесе 103 нөміріне хабарласыңыз.*"
    ),
    "en": (
        "Your request requires direct coordination with a foundation staff member (scheduling, logistics, "
        "partnership, or individual assessment). I have routed your inquiry to the 'Balam-ai' Call Center operator:\n\n"
        "- **Call Center Phone:** +7 (708) 917-75-13\n"
        "- **WhatsApp:** +7 (707) 915-73-63\n"
        "- **Working Hours:** Mon — Fri, 08:00 — 18:00"
    ),
}

ESCALATION_ADDENDUM: dict[QueryLang, str] = {
    "ru": (
        "\n\n---\n"
        "👩‍💼 **Передача оператору (заглушка WhatsApp-бота):** Актуальное наличие свободных мест, "
        "статус очереди и запись на первичную оценку уточняются индивидуально. "
        "Для проверки мест обратитесь к оператору: **+7 (708) 917-75-13** или WhatsApp **+7 (707) 915-73-63**."
    ),
    "kk": (
        "\n\n---\n"
        "👩‍💼 **Операторға жолдау (WhatsApp-бот):** Бос орындардың бар-жоғы, кезек мәртебесі және "
        "алғашқы бағалауға жазылу жеке тексеріледі. Нақтылау үшін операторға хабарласыңыз: "
        "**+7 (708) 917-75-13** немесе WhatsApp **+7 (707) 915-73-63**."
    ),
    "en": (
        "\n\n---\n"
        "👩‍💼 **Operator Escalation:** Live seat availability, waiting list status, and initial assessment "
        "scheduling are confirmed individually by our Call Center operator: **+7 (708) 917-75-13** "
        "or WhatsApp **+7 (707) 915-73-63**."
    ),
}


def detect_query_language(text: str) -> QueryLang:
    """Fast heuristic language detector for Russian, Kazakh (literary & colloquial), and English."""
    if KAZAKH_LETTERS_RE.search(text) or COLLOQUIAL_KK_PHRASE_RE.search(text):
        return "kk"

    latin_count = len(LATIN_LETTERS_RE.findall(text))
    cyrillic_count = len(CYRILLIC_LETTERS_RE.findall(text))
    if latin_count >= 3 and latin_count > cyrillic_count:
        return "en"

    tokens = {tok.lower() for tok in WORD_SPLIT_RE.split(text) if tok}
    if tokens & COLLOQUIAL_KK_WORDS:
        return "kk"

    return "ru"


def is_conversational_meta(text: str) -> bool:
    """Detect pure greetings (even with stretched letters/typos), thanks, or meta-questions."""
    stripped = text.strip()
    if len(stripped) > 90:
        return False
    collapsed = re.sub(r"(.)\1+", r"\1", stripped)
    return any(
        pattern.search(stripped) or pattern.search(collapsed)
        for pattern in GREETING_OR_META_PATTERNS
    )


class RAGPipeline:
    """Multilingual Advanced RAG pipeline with Hybrid Search, Query Rewriting & Intent Triage."""

    def __init__(
        self,
        embedder: EmbeddingsClient | None = None,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore(allow_snapshot_if_locked=True)
        self.llm = llm or LLMClient()

    @staticmethod
    def _format_context(chunks: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            title = chunk.get("title", "")
            source = chunk.get("source", "")
            text = chunk.get("text", "").strip()
            blocks.append(
                f'<chunk id="{idx}" title="{title}" source="{source}">\n'
                f"{text}\n"
                f"</chunk>"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _format_history(
        chat_history: list[dict[str, Any]] | None,
        max_messages: int = 4,
    ) -> str:
        if not chat_history:
            return ""
        recent = chat_history[-max_messages:]
        lines: list[str] = []
        for msg in recent:
            role_label = "Пользователь" if msg.get("role") == "user" else "Ассистент"
            content = str(msg.get("content", "")).strip()
            if content:
                lines.append(f"{role_label}: {content}")
        return "\n".join(lines)

    def _rewrite_for_search(self, question: str) -> str:
        """Normalize/translate colloquial KK/EN/mixed queries into a crisp Russian search query."""
        try:
            rewritten = self.llm.generate(
                prompt=question,
                system_instruction=QUERY_REWRITE_SYSTEM_PROMPT,
                temperature=0.0,
            )
            return rewritten.strip().strip('"«»') or question
        except Exception:
            return question

    def _classify_triage(self, question: str) -> TriageLabel:
        """Classify incoming inquiry into AUTO_ANSWER, ANSWER_AND_ESCALATE, or OPERATOR_HANDOFF."""
        q_lower = question.lower()

        # High-precision safety guardrails for medical emergencies / logistics / B2B
        if any(
            kw in q_lower
            for kw in (
                "таблетк",
                "судорог",
                "температур",
                "диагноз постав",
                "лекарств",
                "забрать с адреса",
                "вывоз мебели",
                "подарить 300",
                "от лица компании",
                "мастер-класс на следующей неделе",
                "консультацияга келуге болама ертен",
                "консультацию завтра",
            )
        ):
            return "OPERATOR_HANDOFF"

        try:
            raw = self.llm.generate(
                prompt=f"Сообщение пользователя: {question}",
                system_instruction=TRIAGE_SYSTEM_PROMPT,
                temperature=0.0,
            )
            # Extract JSON even if model adds stray whitespace or backticks
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                label = str(parsed.get("triage", "")).strip().upper()
                if label in ("AUTO_ANSWER", "ANSWER_AND_ESCALATE", "OPERATOR_HANDOFF"):
                    return label  # type: ignore[return-value]
        except Exception:
            pass

        # Conservative fallback if JSON parsing fails
        if any(
            kw in q_lower
            for kw in ("свободное место", "орын бар ма", "очередь", "первичную оценку")
        ):
            return "ANSWER_AND_ESCALATE"
        return "AUTO_ANSWER"

    def answer(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        enable_rewriting: bool = True,
        enable_hybrid: bool = True,
        enable_triage: bool = True,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks and generate a grounded, triaged response."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        lang = detect_query_language(cleaned_question)

        # 1. Pure greetings / language capability meta-questions
        if is_conversational_meta(cleaned_question):
            reply = self.llm.generate(
                prompt=cleaned_question,
                system_instruction=META_SYSTEM_PROMPT,
            )
            return {
                "answer": reply,
                "sources": [],
                "used_fallback": False,
                "rewritten_query": None,
                "triage": "AUTO_ANSWER",
            }

        # 2. Intent Triage (before heavy RAG/generation for pure operator-only cases)
        triage: TriageLabel = "AUTO_ANSWER"
        if enable_triage:
            triage = self._classify_triage(cleaned_question)
            if triage == "OPERATOR_HANDOFF":
                return {
                    "answer": OPERATOR_HANDOFF_TEMPLATES.get(
                        lang, OPERATOR_HANDOFF_TEMPLATES["ru"]
                    ),
                    "sources": [],
                    "used_fallback": True,
                    "rewritten_query": None,
                    "triage": "OPERATOR_HANDOFF",
                }

        # 3. Query Rewriting (for non-Russian queries or multi-intent hybrid queries)
        rewritten_query: str | None = None
        search_query = cleaned_question
        if enable_rewriting and (lang != "ru" or triage == "ANSWER_AND_ESCALATE"):
            rewritten_query = self._rewrite_for_search(cleaned_question)
            search_query = rewritten_query

        # 4. Vector + Optional BM25 Hybrid Search over knowledge base
        query_vector = self.embedder.embed_text(search_query)
        hits = self.store.search(
            query_vector,
            top_k=top_k,
            category=category,
            query_text=search_query,
            hybrid=enable_hybrid,
        )

        if not hits or hits[0]["score"] < min_score:
            return {
                "answer": FALLBACK_ANSWERS.get(lang, FALLBACK_ANSWERS["ru"]),
                "sources": hits,
                "used_fallback": True,
                "rewritten_query": rewritten_query,
                "triage": "OPERATOR_HANDOFF",
            }

        relevant_chunks = [hit for hit in hits if hit["score"] >= min_score]
        context_xml = self._format_context(relevant_chunks)
        history_block = self._format_history(chat_history)

        lang_instruction_map = {
            "kk": (
                "ОБЯЗАТЕЛЬНО отвечай ПОЛНОСТЬЮ на чистом литературном КАЗАХСКОМ языке "
                "(переводи на казахский язык В ТОМ ЧИСЛЕ все заголовки и пункты списков! "
                "НЕ копируй русские заголовки вроде «Медицинская карта», «Организация мероприятий» и не используй киргизские слова вроде «өзгөчө»). "
                "Используй точные казахские термины: "
                "Медицинская карта -> Медициналық карта; Заявление в ЦОН -> ХҚКО-ға (ЦОН) өтініш; "
                "Справка об инвалидности -> Мүгедектік туралы анықтама; Выписка ИПР -> ОЖБ (ИПР) үзінді көшірмесі; "
                "Свидетельство о рождении -> Туу туралы куәлік; Удостоверение личности -> Жеке куәлік; "
                "Прописка в г. Астана -> Астана қаласында тұрақты тіркеу; Организация мероприятий -> Іс-шараларды ұйымдастыру; "
                "Сопровождение детей -> Балаларды сүйемелдеу; Медиа-волонтерство -> Медиа-еріктілік; "
                "Интеллектуальное волонтёрство -> Зияткерлік (pro bono) еріктілік."
            ),
            "en": "Reply completely in clear, polite ENGLISH, translating all headings and facts from the Russian context accurately.",
            "ru": "Отвечай кратко, структурированно и вежливо на РУССКОМ языке.",
        }

        prompt_parts = [
            f"Контекст из базы знаний фонда «Балам-ай»:\n\n{context_xml}"
        ]
        if history_block:
            prompt_parts.append(
                f"Краткая история текущего диалога:\n{history_block}"
            )
        prompt_parts.append(
            f"Оригинальный вопрос пользователя: {cleaned_question}\n\n"
            f"{lang_instruction_map[lang]}\n"
            f"Сформируй точный и завершённый ответ строго по контексту <chunk> со ссылками [1], [2] и т.д."
        )
        user_prompt = "\n\n".join(prompt_parts)

        generated_answer = self.llm.generate(
            prompt=user_prompt,
            system_instruction=SYSTEM_PROMPT,
        )

        if triage == "ANSWER_AND_ESCALATE":
            generated_answer += ESCALATION_ADDENDUM.get(lang, ESCALATION_ADDENDUM["ru"])

        return {
            "answer": generated_answer,
            "sources": relevant_chunks,
            "used_fallback": False,
            "rewritten_query": rewritten_query,
            "triage": triage,
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "RAGPipeline":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


if __name__ == "__main__":
    test_questions = [
        "Какие услуги предоставляет фонд Балам-ай?",
        "калай мен балам айга кире алам?",
        "Нам в ЦОНе предложили выбрать центр. Какие документы нужны и есть ли свободное место?",
        "Какая погода сегодня на Марсе?",
    ]

    with RAGPipeline() as rag:
        for i, q in enumerate(test_questions, start=1):
            print("=" * 70)
            print(f"Test #{i} | Question: {q}")
            result = rag.answer(q)
            if result.get("rewritten_query"):
                print(f"Rewritten search query (RU): {result['rewritten_query']}")
            print(f"Triage: {result.get('triage')} | Used fallback: {result['used_fallback']}")
            print(f"\nAnswer:\n{result['answer']}\n")
            print("Sources:")
            if not result["sources"]:
                print("  (none)")
            for idx, src in enumerate(result["sources"], start=1):
                print(
                    f"  [{idx}] score={src['score']:.4f} | {src['title']} | {src['source']}"
                )
            print()
