import os
from dotenv import load_dotenv, find_dotenv

# 找到 .env 并强制覆盖已有环境变量
load_dotenv(find_dotenv(usecwd=True), override=True)

api_key = os.getenv("OPENAI_API_KEY")
print("OPENAI_API_KEY (masked):", (api_key[:4] + "..." + api_key[-4:]) if api_key else None)