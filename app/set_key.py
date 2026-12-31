"""把 API Key / 接口地址 / 模型名写进 config.py，供 填APIKey.bat 调用。"""

import pathlib
import re
import sys

if len(sys.argv) < 4:
    print("用法: python app/set_key.py <API_KEY> <BASE_URL> <MODEL_NAME>")
    sys.exit(1)

key, base, model = sys.argv[1].strip(), sys.argv[2].strip(), sys.argv[3].strip()
path = pathlib.Path(__file__).with_name("config.py")
text = path.read_text(encoding="utf-8")

text = re.sub(
    r'API_KEY = os\.getenv\("RAG_API_KEY", ".*?"\)',
    f'API_KEY = os.getenv("RAG_API_KEY", "{key}")',
    text,
)
text = re.sub(
    r'BASE_URL = os\.getenv\("RAG_BASE_URL", ".*?"\)',
    f'BASE_URL = os.getenv("RAG_BASE_URL", "{base}")',
    text,
)
text = re.sub(
    r'MODEL_NAME = os\.getenv\("RAG_MODEL_NAME", ".*?"\)',
    f'MODEL_NAME = os.getenv("RAG_MODEL_NAME", "{model}")',
    text,
)
path.write_text(text, encoding="utf-8")

print(f"已写入：MODEL_NAME={model}  BASE_URL={base}  API_KEY={key[:6]}...{key[-4:]}")
