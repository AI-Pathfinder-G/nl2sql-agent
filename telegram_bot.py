import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from agent import query, format_result

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text.strip()
    await update.message.reply_text("조회 중...")

    try:
        result = query(question)
        text = format_result(result)
    except Exception as e:
        text = f"오류가 발생했습니다: {e}"

    await update.message.reply_text(text)


def main():
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    print("NL2SQL 텔레그램 봇 시작...")
    app.run_polling()


if __name__ == "__main__":
    main()
