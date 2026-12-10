"""Render 一键部署 campus-rag —— 只需一个 API Key。

用法（在项目目录或任意位置执行）：
    $env:RENDER_API_KEY = "rnd_xxx"
    python tools/deploy_render.py

步骤：
    1. GET  /v1/owners           取 workspace id
    2. GET  /v1/services         查同名服务，已存在则跳过创建
    3. POST /v1/services         用 GitHub 仓库创建 web 服务（free plan）
    4. 轮询直到服务 live
    5. GET  /api/health          验证真实可访问

不打印、不落盘任何密钥；异常时只报状态码和 message。
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://api.render.com/v1"
REPO = "https://github.com/UwithCf/campus-rag"
SERVICE_NAME = "campus-rag"
BRANCH = "main"


def _key() -> str:
    k = os.environ.get("RENDER_API_KEY", "").strip()
    if not k:
        sys.exit(
            "缺少 RENDER_API_KEY。\n"
            '请先执行：$env:RENDER_API_KEY = "rnd_xxx"\n'
            "（key 在 render.com → Account Settings → API Keys 创建）"
        )
    return k


def call(method: str, path: str, key: str, body: dict | None = None) -> tuple[int, object]:
    """发一个 Render API 请求，返回 (状态码, 解析后的 JSON 或原始文本)。"""
    url = API + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {key}")
    req.add_header("Accept", "application/json")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, (json.loads(raw) if raw.strip() else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def _err(payload: object) -> str:
    """从 Render 错误响应里抽出人能看懂的一句话。"""
    if isinstance(payload, dict):
        for field in ("message", "error", "detail"):
            if payload.get(field):
                return str(payload[field])
    return str(payload)[:300]


def get_owner(key: str) -> tuple[str, str]:
    """返回 (ownerId, 名字)。个人账号只有一条记录。"""
    status, payload = call("GET", "/owners?limit=20", key)
    if status != 200:
        sys.exit(f"取 workspace 失败 [{status}]: {_err(payload)}")
    owners = payload if isinstance(payload, list) else payload.get("data", [])
    owners = [o.get("owner", o) for o in owners]
    if not owners:
        sys.exit("账号下没有任何 workspace，先在 render.com 网页上完成注册引导。")
    first = owners[0]
    return first.get("id", ""), first.get("name", "")


def find_service(key: str) -> dict | None:
    """同名服务已存在就复用，避免重复创建（免费额度有限）。"""
    status, payload = call("GET", "/services?limit=100", key)
    if status != 200:
        return None
    items = payload if isinstance(payload, list) else payload.get("data", [])
    for item in items:
        svc = item.get("service", item)
        if svc.get("name") == SERVICE_NAME:
            return svc
    return None


def create_service(key: str, owner_id: str) -> dict:
    body = {
        "type": "web_service",
        "name": SERVICE_NAME,
        "ownerId": owner_id,
        "repo": REPO,
        "branch": BRANCH,
        "autoDeploy": "yes",
        "serviceDetails": {
            "runtime": "python",
            "plan": "free",
            "region": "oregon",
            "healthCheckPath": "/api/health",
            "envSpecificDetails": {
                "buildCommand": "pip install -r requirements-cloud.txt",
                "startCommand": "python main.py --web --hybrid",
            },
        },
    }
    status, payload = call("POST", "/services", key, body)
    if status not in (200, 201):
        sys.exit(f"创建服务失败 [{status}]: {_err(payload)}")
    return payload.get("service", payload) if isinstance(payload, dict) else {}


def wait_live(key: str, service_id: str, timeout_s: int = 900) -> dict:
    """轮询部署状态，直到 live / 失败 / 超时。"""
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        status, payload = call("GET", f"/services/{service_id}", key)
        if status == 200:
            svc = payload.get("service", payload) if isinstance(payload, dict) else {}
            state = (
                str(svc.get("suspended", ""))
                + "/"
                + str(svc.get("serviceDetails", {}).get("publishStatus", ""))
            )
            if state != last:
                last = state
                print(f"  ... {state}")
            deploy_status = svc.get("serviceDetails", {}).get("publishStatus", "")
            if deploy_status == "live":
                return svc
        time.sleep(15)
    print("  超时，但这不代表失败：Render 免费实例首次构建可能要 10-15 分钟。")
    return {}


def probe(url: str) -> bool:
    """真去请求一次 /api/health，确认公网能访问。"""
    for _ in range(20):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
                print(
                    f"  /api/health → {resp.status}  {json.dumps(body, ensure_ascii=False)[:200]}"
                )
                return resp.status == 200 and body.get("status") == "ok"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            # 实例刚起来时可能 502/连接被拒，属于正常等待过程
            time.sleep(20)
    return False


def main() -> None:
    key = _key()
    print("[1/5] 取 workspace ...")
    owner_id, owner_name = get_owner(key)
    print(f"  workspace: {owner_name} ({owner_id})")

    print("[2/5] 查是否已有同名服务 ...")
    existing = find_service(key)
    if existing:
        svc = existing
        print(f"  已存在，复用 {svc.get('id')}")
    else:
        print(f"  没有，开始创建（源 {REPO}@{BRANCH}）...")
        svc = create_service(key, owner_id)
        print(f"  已创建 {svc.get('id')}")

    service_id = svc.get("id", "")
    url = svc.get("serviceDetails", {}).get("url", "") or svc.get("url", "")

    print("[3/5] 等构建完成 ...")
    live = wait_live(key, service_id)
    url = live.get("serviceDetails", {}).get("url", "") or url

    print("[4/5] 探测公网健康检查 ...")
    if url and probe(f"{url.rstrip('/')}/api/health"):
        print("[5/5] 部署成功")
        print(f"  网址: {url}")
        print(f"  健康: {url.rstrip('/')}/api/health")
    else:
        print("[5/5] 还没起来，去 render.com 控制台看 Logs；常见原因是构建还在跑。")
        print(f"  控制台: https://dashboard.render.com/web/{service_id}")
        sys.exit(1)


if __name__ == "__main__":
    main()
