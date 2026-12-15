"""PythonAnywhere Web 标签页里要填的 WSGI configuration file。

仓库放在哪，就把这个文件的绝对路径填到 PythonAnywhere 的输入框里，例如::

    /home/你的用户名/campus-rag/pythonanywhere_wsgi.py

**不需要修改本文件**：PROJECT_DIR 由文件所在位置自动推断。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from campus_rag.wsgi import application  # noqa: E402, F401
