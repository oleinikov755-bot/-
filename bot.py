import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.error import NetworkError, TimedOut
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("chem_bot")

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
KB_PATH = Path(os.getenv("KB_PATH", "data/tickets.json"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# можно указать несколько моделей через запятую: если первая недоступна, берётся следующая
GEMINI_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.5-flash").split(",")
    if m.strip()
]
MAX_QUESTIONS_PER_PHOTO = 10
AI_FALLBACK = os.getenv("AI_FALLBACK", "1") != "0"  # отвечать нейросетью, если в базе нет
METHOD = "Методичка"  # так помечены записи из методички
EXTRA = "Доп. материалы"  # уникальные записи из остальных файлов

CONFIDENT_COVERAGE = 0.6  # какую долю слов вопроса должен покрывать найденный билет
MIN_COVERAGE = 0.45  # ниже этого считаем, что в базе ничего нет
MAX_SIMILAR = 3


STOP = set("""
как что это для при или его они про так там тут все всё вот был была были быть есть нет чем
какой какая какое какие каков такое такой какого чего этого этом эти эту раз два три
расскажи расскажите объясни объясните скажи скажите ответь ответьте вопрос вопросы ответ
пожалуйста можно нужно надо мне меня тебе под над без между через после перед
по на из от до за не ни да но во со об бы ли же мы вы он она оно их ее её им ей
""".split())


def tokenize(text: str) -> list[str]:
    # грубый «стемминг»: первые 5 букв, чтобы ловить разные падежи и окончания
    return [
        w[:5]
        for w in re.findall(r"\w+", text.lower())
        if len(w) >= 2 and w not in STOP
    ]


def ticket_numbers(label: str) -> set[str]:
    return {str(int(n)) for n in re.findall(r"\d+", label or "")}


class KnowledgeBase:
    K1, B = 1.5, 0.75
    Q_WEIGHT = 3.0  # совпадение в тексте вопроса важнее, чем в ответе

    def __init__(self, path: Path):
        self.path = path
        self.load()

    def load(self):
        self.items: list[dict] = []
        self.q_counts: list[Counter] = []
        self.a_counts: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.max_idf = 1.0
        self.version = "нет"
        if not self.path.exists():
            log.warning("База не найдена: %s", self.path)
            return
        raw = self.path.read_bytes()
        self.version = hashlib.md5(raw).hexdigest()[:8]
        data = json.loads(raw.decode("utf-8"))
        for it in data:
            q, a = it.get("question", "").strip(), it.get("answer", "").strip()
            if not q or not a:
                continue
            self.items.append(
                {
                    "ticket": it.get("ticket", ""),
                    "num": str(it.get("num", "")),
                    "question": q,
                    "answer": a,
                    "images": it.get("images", []),
                }
            )
            self.q_counts.append(Counter(tokenize(q)))
            self.a_counts.append(Counter(tokenize(a)))
        n = len(self.items)
        df = Counter()
        for qc, ac in zip(self.q_counts, self.a_counts):
            df.update(set(qc) | set(ac))
        self.idf = {t: math.log((n + 1) / (d + 0.5)) + 1 for t, d in df.items()}
        self.max_idf = max(self.idf.values(), default=1.0)
        self.avg_q = sum(sum(c.values()) for c in self.q_counts) / max(n, 1) or 1
        self.avg_a = sum(sum(c.values()) for c in self.a_counts) / max(n, 1) or 1
        log.info("Загружено записей: %d, версия базы: %s", n, self.version)

    def by_ticket(self, number: str) -> list[dict]:
        return [it for it in self.items if number in ticket_numbers(it["ticket"])]

    def _bm25(self, counts: Counter, avg: float, tokens) -> float:
        dl = sum(counts.values())
        total = 0.0
        for t in tokens:
            tf = counts.get(t, 0)
            if tf:
                total += self.idf[t] * tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * dl / avg))
        return total

    def search(self, query: str):
        """Возвращает список (score, coverage, item), лучшие первыми."""
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return []
        # слово, которого нет во всей базе, сильно снижает покрытие
        total = sum(self.idf.get(t, self.max_idf * 1.5) for t in q_tokens)
        results = []
        for item, qc, ac in zip(self.items, self.q_counts, self.a_counts):
            matched = [t for t in q_tokens if t in qc or t in ac]
            if not matched:
                continue
            score = self.Q_WEIGHT * self._bm25(qc, self.avg_q, q_tokens) + self._bm25(ac, self.avg_a, q_tokens)
            coverage = sum(self.idf[t] for t in matched) / total
            results.append((score, coverage, item))
        results.sort(key=lambda r: r[0], reverse=True)
        return results


def ensure_data():
    """Если папки data нет, но рядом лежит data.zip, распаковываем базу из архива."""
    archive = Path("data.zip")
    if archive.exists():  # при каждом запуске берём свежую базу из архива
        with zipfile.ZipFile(archive) as z:
            z.extractall(".")
        log.info("База распакована из data.zip")


ensure_data()
kb = KnowledgeBase(KB_PATH)


def item_label(it: dict) -> str:
    return it["ticket"] + (f", {it['num']}" if it["num"] else "")


def format_item(it: dict) -> str:
    head = ""
    if it["ticket"]:
        head = it["ticket"] + (f", вопрос {it['num']}" if it["num"] else "") + "\n"
    return f"{head}{it['question']}\n\n{it['answer']}"


def split_message(text: str, limit: int = 4000) -> list[str]:
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    parts.append(text)
    return parts


async def send_long(update: Update, text: str):
    for part in split_message(text):
        await update.message.reply_text(part)


async def send_images(update: Update, images: list[str]):
    for rel in images[:10]:
        path = KB_PATH.parent / rel
        if not path.exists():
            log.warning("Нет файла картинки: %s", path)
            continue
        try:
            with open(path, "rb") as f:
                await update.message.reply_photo(f)
        except Exception:
            # слишком маленькие или необычные картинки Telegram не принимает как фото
            with open(path, "rb") as f:
                await update.message.reply_document(f)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Я помогаю готовиться к экзамену по химии.\n\n"
        "Что можно прислать:\n"
        "• вопрос своими словами\n"
        "• номер билета: «билет 5»\n"
        "• номер вопроса методички: «вопрос 315»\n"
        "• фото с вопросами — я распознаю их и отвечу\n\n"
        "/list — что есть в базе\n"
        "/reload — перечитать базу"
    )


def ranges(nums: list[int]) -> str:
    nums = sorted(set(nums))
    parts, start_n, prev = [], None, None
    for n in nums:
        if start_n is None:
            start_n = prev = n
        elif n == prev + 1:
            prev = n
        else:
            parts.append(f"{start_n}–{prev}" if prev != start_n else str(start_n))
            start_n = prev = n
    if start_n is not None:
        parts.append(f"{start_n}–{prev}" if prev != start_n else str(start_n))
    return ", ".join(parts)


async def list_tickets(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not kb.items:
        await update.message.reply_text("База пока пуста.")
        return
    tickets = [it for it in kb.items if it["ticket"].startswith("Билет")]
    method = [int(it["num"]) for it in kb.items if it["ticket"] == METHOD and it["num"].isdigit()]
    extra = [it for it in kb.items if it["ticket"] == EXTRA]
    t_nums = [int(n) for it in tickets for n in ticket_numbers(it["ticket"])]
    await update.message.reply_text(
        f"В базе {len(kb.items)} записей. Версия базы: {kb.version}.\n\n"
        f"Билеты: {ranges(t_nums)} ({len(tickets)} вопросов).\n"
        f"Методичка: вопросы {ranges(method)} ({len(method)} шт.).\n"
        f"Доп. материалы: {len(extra)} записей из других файлов (ищутся по смыслу, без номеров).\n\n"
        "Номера, которых нет в списке, в присланных файлах отсутствовали."
    )


async def reload_kb(update: Update, context: ContextTypes.DEFAULT_TYPE):
    kb.load()
    await update.message.reply_text(f"База перезагружена. Записей: {len(kb.items)}.")


def answer_query(text: str) -> tuple[str, list[str], str]:
    """Возвращает (текст, картинки, статус). Статус: ok / suggest / none."""
    low = text.lower()
    m_t = re.search(r"билет\w*\s*(\d+)", low) or re.search(r"(\d+)\s*-?\s*(?:й\s+)?билет", low)
    m_v = re.search(r"(?:вопрос\w*|№)\s*(\d+)", low) or re.search(r"(\d+)\s*-?\s*(?:й\s+)?вопрос", low)

    if m_t and m_v:  # «билет 5, вопрос 3»
        t_num = str(int(m_t.group(1)))
        q_num = str(int(m_v.group(1)))
        items = [i for i in kb.by_ticket(t_num) if i["num"] == q_num]
        if items:
            return format_item(items[0]), items[0]["images"], "ok"
        return f"Билет {t_num}, вопрос {q_num} в базе не найден. Список: /list", [], "ok"

    if m_t:
        number = str(int(m_t.group(1)))
        items = kb.by_ticket(number)
        if items:
            return (
                "\n\n———\n\n".join(format_item(i) for i in items),
                [img for i in items for img in i["images"]],
                "ok",
            )
        return f"Билет {number} в базе не найден. Список: /list", [], "ok"

    if m_v:
        number = str(int(m_v.group(1)))
        items = [i for i in kb.items if i["ticket"] == METHOD and i["num"] == number]
        if items:
            return format_item(items[0]), items[0]["images"], "ok"
        return f"Вопроса {number} методички в базе нет. Что есть: /list", [], "ok"

    results = kb.search(text)
    if not results or results[0][1] < MIN_COVERAGE:
        return "Не нашёл ничего похожего в базе.", [], "none"

    best_score, best_cov, best = results[0]
    is_task = re.search(r"\d", text) and re.search(r"рассчита|вычисл|найд|определит|сколько|чему равн|задач", low)
    if is_task and best_cov < 0.85:
        return "Похоже на расчётную задачу, в базе её нет.", [], "none"
    if best_cov >= CONFIDENT_COVERAGE:
        reply = format_item(best)
        similar = [
            f"{item_label(r[2])}: {r[2]['question']}"
            for r in results[1 : MAX_SIMILAR + 1]
            if r[0] >= best_score * 0.6 and r[1] >= CONFIDENT_COVERAGE * 0.7
        ]
        if similar:
            reply += "\n\nПохожие вопросы в базе:\n" + "\n".join(f"• {q}" for q in similar)
        return reply, best["images"], "ok"

    options = "\n".join(
        f"• {item_label(r[2])}: {r[2]['question']}" for r in results[:MAX_SIMILAR]
    )
    return (
        "Точного совпадения нет. Может, это что-то из этого?\n\n"
        f"{options}\n\nНапиши вопрос полнее или номер вопроса."
    ), [], "suggest"


async def answer_full(question: str) -> tuple[str, list[str]]:
    """Ответ из базы; если в базе ничего нет — короткий ответ нейросети (с пометкой)."""
    text, images, status = answer_query(question)
    if status == "none" and AI_FALLBACK and GEMINI_API_KEY:
        try:
            ai = await ai_answer(question)
        except (GeminiError, httpx.HTTPError):
            log.exception("Не удалось получить ответ нейросети")
            return text, images
        if ai:
            return "В базе ответа нет. Ответ нейросети (сверь с методичкой):\n\n" + ai, []
    return text, images


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    if not kb.items:
        await update.message.reply_text("База билетов пока пуста.")
        return
    reply, images = await answer_full(text)
    await send_long(update, reply)
    await send_images(update, images)


# ---------- Фото: распознавание вопросов через Gemini ----------

EXTRACT_PROMPT = (
    "На изображении вопросы или задания по химии (печатные или рукописные, их может быть несколько). "
    "Выпиши каждый вопрос отдельно, дословно, на языке оригинала. "
    "Формулы записывай обычным текстом (H2SO4, Fe3+, ->). "
    "Если на изображении нет вопросов, верни пустой список. "
    "Ответь только JSON-массивом строк."
)


class GeminiError(Exception):
    pass


async def gemini(parts: list[dict], json_mode: bool) -> str:
    config = {}
    if json_mode:
        config["responseMimeType"] = "application/json"
    body = {"contents": [{"parts": parts}], "generationConfig": config}
    last_status = None
    async with httpx.AsyncClient(timeout=90) as http:
        for model in GEMINI_MODELS:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            resp = None
            for attempt in range(3):
                resp = await http.post(url, json=body, headers={"x-goog-api-key": GEMINI_API_KEY})
                last_status = resp.status_code
                if resp.status_code in (429, 500, 503) and attempt < 2:
                    await asyncio.sleep(3 * (attempt + 1))
                    continue
                break
            if resp.status_code == 404:  # модель отключена или недоступна — пробуем следующую
                log.warning("Модель %s недоступна, пробую следующую", model)
                continue
            if resp.status_code != 200:
                log.error("Gemini %s: %s", resp.status_code, resp.text[:500])
                raise GeminiError(str(resp.status_code))
            try:
                return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError, ValueError):
                log.error("Неожиданный ответ Gemini: %s", resp.text[:500])
                raise GeminiError("bad response")
    log.error("Ни одна из моделей не доступна: %s", GEMINI_MODELS)
    raise GeminiError(str(last_status))


async def extract_questions(image_bytes: bytes, mime_type: str) -> list[str]:
    text = await gemini(
        [
            {"text": EXTRACT_PROMPT},
            {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}},
        ],
        json_mode=True,
    )
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        questions = [str(q).strip() for q in data if str(q).strip()]
    except (ValueError, TypeError):
        questions = [text.strip()] if text.strip() else []
    return questions[:MAX_QUESTIONS_PER_PHOTO]


AI_PROMPT = (
    "Ты преподаватель общей, физической и коллоидной химии для студентов медицинского вуза. "
    "Ответь на вопрос кратко и по существу: 3–8 предложений или короткий расчёт по шагам. "
    "Формулы пиши обычным текстом с юникодом (H₂SO₄, Fe³⁺, →), без LaTeX и без markdown. "
    "Если вопрос не по химии, ответь ровно: «Это не вопрос по химии.»\n\nВопрос: "
)


async def ai_answer(question: str) -> str:
    text = await gemini([{"text": AI_PROMPT + question}], json_mode=False)
    text = text.replace("**", "").strip()
    return "" if text.startswith("Это не вопрос по химии") else text


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    if not GEMINI_API_KEY:
        await msg.reply_text("Распознавание фото не настроено: нет GEMINI_API_KEY в файле .env.")
        return
    if not kb.items:
        await msg.reply_text("База билетов пока пуста.")
        return

    if msg.photo:
        tg_file = await msg.photo[-1].get_file()
        mime = "image/jpeg"
    else:
        tg_file = await msg.document.get_file()
        mime = msg.document.mime_type or "image/jpeg"

    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    image_bytes = bytes(await tg_file.download_as_bytearray())

    try:
        questions = await extract_questions(image_bytes, mime)
    except GeminiError as e:
        if str(e) == "429":
            await msg.reply_text("Достигнут лимит запросов к распознаванию. Подожди минуту и отправь фото ещё раз.")
        else:
            await msg.reply_text("Не удалось прочитать фото. Попробуй ещё раз или напиши вопрос текстом.")
        return
    except httpx.HTTPError:
        log.exception("Сетевая ошибка при обращении к Gemini")
        await msg.reply_text("Не удалось связаться с сервисом распознавания. Попробуй ещё раз чуть позже.")
        return

    if not questions:
        await msg.reply_text("Не увидел на фото вопросов. Попробуй сфотографировать чётче или напиши текстом.")
        return

    for i, q in enumerate(questions, 1):
        header = f"Вопрос {i} (распознано): {q}" if len(questions) > 1 else f"Распознано: {q}"
        reply, images = await answer_full(q)
        await send_long(update, f"{header}\n\n{reply}")
        await send_images(update, images)


def build_app():
    builder = (
        ApplicationBuilder()
        .token(TELEGRAM_TOKEN)
        .connect_timeout(30)
        .read_timeout(30)
        .write_timeout(30)
        .pool_timeout(30)
    )
    proxy = os.getenv("TELEGRAM_PROXY", "").strip()  # например http://127.0.0.1:7890, если Telegram заблокирован
    if proxy:
        builder = builder.proxy(proxy).get_updates_proxy(proxy)
    app = builder.build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("list", list_tickets))
    app.add_handler(CommandHandler("reload", reload_kb))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_photo))
    return app


def main():
    # если при запуске нет связи с Telegram, бот не вылетает, а пробует снова
    while True:
        try:
            app = build_app()
            log.info("Бот запущен")
            app.run_polling()
            break  # обычная остановка по Ctrl+C
        except (NetworkError, TimedOut) as e:
            log.warning("Нет связи с Telegram (%s). Повтор через 15 секунд. Остановить: Ctrl+C.", type(e).__name__)
            time.sleep(15)


if __name__ == "__main__":
    main()
