# 免费云平台部署 · campus-rag

目标：拿到一个能公网访问的 HTTPS 地址，写进简历/作品集。

不需要买服务器，不需要备案。下面几条路都试过，结论先说：

| 方案 | 要绑卡吗 | 能长期在线吗 | 实测结果 |
|---|---|---|---|
| **A. SSH 隧道（localhost.run）** | 不要 | 电脑开着就在 | ✅ **已跑通，推荐** |
| B. Render 免费实例 | 官方称免费 Web 层无需信用卡（2026-12 检索；控制台以实际页面为准） | 会休眠 | ⚠️ 本机此前尝试时控制台要求添加支付方式 |
| C. Railway 免费档 | 不要（官方 Free 计划 2026-12 确认） | 有免费额度，域名固定，会按需唤醒 | 配置已备好，未实测 |
| D. Koyeb 免费实例 | 新用户不再提供免费档（2026-02 并入 Mistral，仅旧免费/Starter 组织保留） | — | 新注册只能付费 |
| E. Zeabur 免费档 | — | **已停服** | 2026-12-01 起停止服务，12-31 前关闭 |
| F. cloudflared 快速隧道 | 不要 | 电脑开着就在 | ❌ 本机 DNS 不解析，530 |
| **G. PythonAnywhere 免费号** | 不要 | 免费 Web App 闲置 1 个月到期，需续期；域名固定 | ✅ **推荐要固定域名时用这个** |

复核日期：2026-12-15（外部平台政策以官方最新公告为准）。如果你只有储蓄卡，现在有两条路：

- 想**今天就看到公网地址** → 方案 A（SSH 隧道），实测跑通，但地址随会话变
- 想**要个固定的域名** → 方案 G（PythonAnywhere），免绑卡，仓库已有 WSGI
  适配层；免费 Web App 闲置 1 个月到期，到期前需登录控制台点击续期/重新启用。
  Railway（方案 C）配置也备好了，但没实测

项目已经做了云平台适配（读 `PORT` 环境变量、监听 `0.0.0.0`、处理 SIGTERM），
**不需要改任何代码**：容器平台走 HTTP 模式，PythonAnywhere 走方案 G 的现成
WSGI 入口。

---

## 方案 A：SSH 隧道（推荐，零注册零绑卡）

原理：用 Windows 自带的 `ssh` 把本机 8000 端口反向转发到 `localhost.run`，
对方给你一个 `https://xxxx.app.lhr.life` 地址，自带 TLS。不用装任何东西，
不用注册，不用绑卡。

### 一条命令启动

在 `campus-rag` 目录下：

```powershell
powershell -ExecutionPolicy Bypass -File start-public.ps1
```

脚本会先确保本地 8000 端口有服务，再开隧道。看到这样一行就是成功了：

```
https://db5b264ec4c3e1.app.lhr.life tunneled with tls termination
```

这个地址可以直接发给别人，手机上也能打开。

### 不想用脚本，手动两步

```powershell
# 第一步：起本地服务（新窗口，保持开着）
python main.py --web --hybrid

# 第二步：开隧道（另一个窗口，保持开着）
ssh -T -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL `
    -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes `
    -R 80:127.0.0.1:8000 nokey@localhost.run
```

> **必须写 `127.0.0.1`，不能写 `localhost`。**
> 这是实测踩到的坑：Windows 上 `localhost` 会优先解析成 IPv6 的 `::1`，
> 而 Python 的 `HTTPServer` 只监听 IPv4，SSH 转发连不上后端，
> 公网访问就报 `502 no tunnel`。写成 `127.0.0.1` 强制走 IPv4 就正常了。

### 这个方案的边界，别在面试时被问懵

- **地址会变**：每次重启隧道都是一个新域名，没有固定地址。
- **电脑必须开着**：关窗口 / 关机 / 断网，地址立刻失效。
- **免费档限速**：官方文档写明所有免费隧道共享带宽池，访问慢是正常的。
  实测一次检索请求约 17 秒（本地是亚秒级），慢在隧道不在服务。
- **没有鉴权**：拿到地址的人都能访问，演示完记得关掉窗口。

想要固定域名 + 独立带宽，得买 custom domain 套餐。免费档做不到。

### 验证它真的通了

本地跑没用，要从外网打一遍：

```powershell
$u = "https://你的地址.app.lhr.life"
curl.exe "$u/api/health"
curl.exe "$u/api/search?q=图书馆几点开门&k=3"
curl.exe "$u/" -o page.html     # 首页约 27KB
```

期望：`/api/health` 返回 `"status": "ok"`，`/api/search` 返回 3 条命中，
首页 200。

---

## 方案 B：Render（免费实例；官方称免绑卡，本机此前控制台要求绑卡）

1. 打开 <https://render.com>，用 GitHub 账号注册

   > **注意（2026-12 本机实测 + 官方复核）**：注册本身不用卡；官方免费 Web
   > Service 说明称无需信用卡（2026-12-15 检索）。但本机此前尝试建第一个
   > Web Service 时，控制台要求先在 Billing → Payment Method 添加银行卡，
   > 否则创建接口返回 `402 Payment information is required`；**以账号实际
   > 控制台为准**。绑卡时会做 **$1 临时授权**（只验证卡，不扣款），免费实例
   > 750 小时/月。不想折腾支付方式就走方案 A 或 G。

   **绑卡具体在哪点**：登录后打开 <https://dashboard.render.com/billing>，
   页面中间找到 **Payment Method** 卡片（当前显示 `No card on file.`），
   点卡片右侧的 **`+ Add Card`**：

   ![Render Billing 页的 Add Card 按钮](images/render-add-card.png)

   弹出的 **Add Card** 窗口只有四个字段：

   | 字段 | 说明 |
   |---|---|
   | Full name | 持卡人姓名，一般已预填 |
   | Country or region | 选卡片所属国家/地区（默认 United States） |
   | Address | 账单地址，填卡的开户地址即可 |
   | Card number / MM/YY / CVC | 卡号、有效期、安全码（Stripe 托管，Render 不存卡号） |

   窗口底部小字是 `To verify your card, Render will perform a temporary
   authorization for $1 USD. You won't be charged.`——确认无误后点黑色
   **Add Card** 按钮提交。银行侧可能推一条 $1 的消费短信，那是授权不是扣款，
   通常几小时内自动撤销。

2. **New → Web Service**
3. 填仓库地址：`https://gitee.com/shi-yuanxiang/campus-rag`
4. 按下面填：

   | 字段 | 值 |
   |---|---|
   | Runtime | `Python 3` |
   | Build Command | `pip install -r requirements-cloud.txt` |
   | Start Command | `python main.py --web --hybrid` |
   | Health Check Path | `/api/health` |
   | Instance Type | `Free` |

5. **Environment Variables**（可选，启用 AI 回答才需要）：

   ```
   CAMPUS_RAG_BASE_URL = https://open.bigmodel.cn/api/paas/v4
   CAMPUS_RAG_API_KEY  = 你的密钥
   CAMPUS_RAG_MODEL    = glm-4.7-flash
   ```

   > 密钥只放平台的环境变量里，**不要写进仓库**。

6. Create Web Service → 等 2~3 分钟 → 拿到 `https://xxx.onrender.com`

免费实例的限制（写进文档是为了不让你面试时被问懵）：

- **15 分钟无访问会休眠**，下次访问要冷启动约 30~60 秒
- 每月 750 小时运行额度
- 演示前先自己访问一次"预热"

---

## 方案 C：Railway（免绑卡）

官方 pricing 页（2026-12 取材）Free 档写明 **`No credit card required`**，
含 `$5 of monthly usage credits`、`services wake on request`，
单服务上限 `1 vCPU / 0.5 GB RAM`、`0.5 GB volume`。

这是官方明确写明免绑卡、又能给固定域名的免费档之一（Render 官方也自称
免费 Web Service 无需信用卡；本项目未在 Railway 做过真实构建验证）。
对「只有储蓄卡」的用户，它是除 PythonAnywhere 之外的备选。

1. <https://railway.app> 注册（GitHub 账号）
2. **New Project → Deploy from GitHub repo**

   > 注意：Railway 只能连 **GitHub**，不能直接填 Gitee 地址。
   > 本仓库已经镜像到 <https://github.com/UwithCf/campus-rag>，用 GitHub 那个。

3. **Variables** 里加 `CAMPUS_RAG_*`（同方案 B）
4. **Settings → Networking → Generate Domain** 拿公网地址

Free 档实际给的东西（官方 Free plan 文档，2026-12 取材）：

- 每个 workspace 每月 **$5 额度**，不滚存；额度用完服务停到下个计费周期，
  数据不删
- **1 个项目 / 3 个服务**，每服务 1 vCPU、0.5 GB RAM、1 GB 临时盘、
  0.5 GB volume
- 每个服务一个 `*.up.railway.app` 域名，**这个域名长期有效**（变的是
  「自定义域名」——容器服务在 Free 档不给自定义域名，试用期才给）
- **服务会休眠**：5~10 分钟没有出站流量就睡，下次请求自动唤醒，睡觉不计
  CPU/内存费。所以演示前先自己访问一次预热
- $5 大致相当于「500 MB 内存常驻一个月」或「0.25 vCPU 常驻一个月」或
  「100 GB 出网流量」三选一，实际是三者一起扣

### 仓库里为 Railway 准备的文件（别删）

Railway 的构建器叫 **Railpack**，它默认的 Python 构建只把 6 个依赖清单文件
拷进安装层：`requirements.txt`、`pyproject.toml`、`Pipfile`、`poetry.lock`、
`uv.lock`、`pdm.lock`。本项目为了「本地零依赖」，真正的云端依赖放在
`requirements-cloud.txt` 这个**非标准文件名**里，它不在上面那份白名单中——
不额外声明的话，构建时那个文件根本不在上下文里，`pip install -r` 会直接
报「文件不存在」。

所以仓库根目录放了 `railpack.json`，显式把该文件加进 install 步骤的输入：

```json
{
  "$schema": "https://schema.railpack.com",
  "steps": {
    "install": {
      "inputs": ["...", { "local": true, "include": ["requirements-cloud.txt"] }],
      "commands": ["...", "pip install -r requirements-cloud.txt"]
    }
  }
}
```

两处 `"..."` 是「保留 Railpack 自动生成的默认项」，自定义项追加在后面。
同时仓库里还有：

- `railway.json` — 构建器选 `RAILPACK`、启动命令 `python main.py --web --hybrid`、
  健康检查 `/api/health`、失败重启策略
- `.python-version` — 内容 `3.12`，Railpack 通过 mise 读它选 Python 版本
- `Procfile` — 给不读 `railway.json` 的平台（如 Render）看的同一份启动命令

### 这个方案的可信度

`railpack.json` 里用的两个语法——`{"local": true, "include": [...]}` 局部层、
`"..."` 数组追加——都在 <https://railpack.com/config/file> 的官方文档里，
结构另外用 `railpack v0.46.1` 导出的 JSON Schema 逐字段核对过；`railway.json`
的字段则是拿 <https://railway.com/railway.schema.json> 校验过的。

但**没有真正在 Railway 上跑过一次构建**：本机没有 docker，`railpack plan`
要先下载 mise（95 MB）而这里 GitHub 大文件传输一直中断。所以配置有据可依，
实际能否一次构建成功，**以你第一次部署的构建日志为准**。若构建失败，
第一眼看日志里 `pip install -r requirements-cloud.txt` 那一行是不是
`No such file or directory`——如果是，说明 `inputs` 那段没被识别。

---

## 方案 D：Koyeb（新用户已无免费档）

Koyeb 于 2026-02-17 宣布并入 Mistral AI；2026-12-15 复核其定价页只列
Pro（$29/月）、Scale（$299/月）与 Enterprise，**新注册用户只能付费**；
旧免费/Starter 组织会被保留，但不能新开免费实例。**不要再按旧教程部署。**
如果你有可用的旧组织，入口仍是 Create Service → GitHub → Run command
`python main.py --web --hybrid`，Open HTTP port 自动注入。

---

## 方案 E：Zeabur（已停服，勿选）

Zeabur 官方公告：2026-12-01 起暂停共享集群，2026-12-31 前所有独立服务器和共享集群关闭，并停止新购。**不要再按这个方案部署。**

---

## 方案 F：cloudflared 快速隧道（本机实测失败）

`cloudflared tunnel --url http://127.0.0.1:8000` 理论上能拿到
`https://xxx.trycloudflare.com`，但本机实测：

- 隧道进程显示 `Registered tunnel connection`，也打印了地址
- 但该域名 **DNS 根本不解析**（本机 DNS、8.8.8.8、nslookup 全部 NXDOMAIN）
- 强行 `--resolve` 到 Cloudflare 边缘 IP，返回 **HTTP 530**

换 `--protocol http2` 重启也一样。这条路在本网络环境下不通，
如果你在别的网络想试，命令是：

```powershell
& "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:8000 --no-autoupdate
```

---

## 方案 G：PythonAnywhere（免绑卡、固定域名；免费 Web App 闲置 1 个月到期）

这是「只有储蓄卡，又想要固定域名」时最省事的一条路。免费 Beginner 账号
不给出站任意网络访问，但**不要求绑卡**，域名形如
`https://<用户名>.pythonanywhere.com`，自带 HTTPS。注意：2026-01-15 之后
注册的免费账号，Web App 闲置 1 个月会到期（平台会邮件提醒），到期前需登录
控制台点击续期/重新启用；2026-01-15 之前注册的老免费号保留 MySQL 与一个
每日定时任务，新号没有定时任务。

> 重要边界：免费号的出站网络是白名单制，访问不了任意大模型 API。
> 所以下面默认只开**检索模式**（`/api/search` 正常，`/api/ask` 返回 503），
> 这和功能设计一致，不是部署失败。要 AI 回答得用付费号或把 API 域名加白名单。

### 1. 注册并拉代码

1. 打开 <https://www.pythonanywhere.com>，选 **Beginner**（免费，不要卡）。
2. 进 **Console → Bash**，执行（把 `<你的用户名>` 换成注册名）：

```bash
git clone https://gitee.com/shi-yuanxiang/campus-rag.git ~/campus-rag
cd ~/campus-rag
```

GitHub 镜像同样可用：`https://github.com/UwithCf/campus-rag.git`。

### 2. 可选：装 PDF 解析依赖

核心检索只用标准库，**这一步可以跳过**。要看 PDF 手册再装：

```bash
pip install --user pypdf
```

装完用 `/api/health` 的 `pdf` 字段确认（见下方自检）。

### 3. 创建 Web App

1. 进 **Web** 标签 → **Add a new web app**。
2. 选 **Manual configuration**（不要选框架模板），Python 版本选 **3.12**（项目要求 Python 3.12+，见 README 与 CI；pyproject 目前只有 ruff 配置、没有 requires-python 元数据）。
3. 创建后别急着 Reload，先改 WSGI 配置文件。

### 4. 填 WSGI 配置文件

在 Web 页面点开 **WSGI configuration file** 的链接（形如
`/var/www/<用户名>_pythonanywhere_com_wsgi.py`），把内容整个替换为：

```python
import os
import sys

PROJECT_DIR = "/home/<你的用户名>/campus-rag"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# 可选：配了大模型 API 才加这三行；免费号出站受限，通常跳过。
# os.environ["CAMPUS_RAG_API_KEY"] = "你的密钥"
# os.environ["CAMPUS_RAG_BASE_URL"] = "https://api.deepseek.com"
# os.environ["CAMPUS_RAG_MODEL"] = "deepseek-chat"

from campus_rag.wsgi import application  # noqa: E402,F401
```

注意两点：

- `PROJECT_DIR` 必须是**绝对路径**，且 `<你的用户名>` 要换成实际注册名；
  PythonAnywhere 的 home 目录是 `/home/<用户名>`，不是本机路径。
- 不要把密钥提交进 Git。WSGI 配置文件在平台的 `/var/www` 下，不在仓库里，
  放在这里比写进代码安全。

仓库根目录的 `pythonanywhere_wsgi.py` 也是同一份逻辑（会自动按文件位置推断
项目目录），想参照可以打开看；但平台默认加载的是它自己的 WSGI 文件，
直接按上面贴最稳妥。

### 5. Reload 并验证

回到 Web 页面点绿色的 **Reload** 按钮，然后打开：

```
https://<你的用户名>.pythonanywhere.com/api/health
```

应该看到 `{"status": "ok", ...}`。再试：

```
https://<你的用户名>.pythonanywhere.com/api/search?q=奖学金&k=3
https://<你的用户名>.pythonanywhere.com/
```

分别返回检索结果和首页。具体字段见下面「部署后自检」。

### 6. 更新代码

```bash
cd ~/campus-rag
git pull
```

然后回 Web 页面 **Reload**。改了 `data/` 里的手册也要 Reload 才会重新建索引。

### 这个方案的坑

- 免费号**只有一个 Web App**，且不支持自定义启动命令，所以走 WSGI 而不是
  `python main.py --web`。
- **免费 Web App 闲置 1 个月到期**（2026-01-15 后新号规则）：到期前登录
  控制台点击续期/重新启用，否则站点下线；平台会提前发邮件提醒（别全靠邮件，
  到期日会显示在 Web 页面顶部）。
- 免费号出站白名单：大模型 API 调不通，`/api/ask` 返回 503 是正常的。
- 会话历史存在进程内存里（`SessionStore`），平台回收 worker 后会清空（前端刷新即可）。
  PythonAnywhere 免费号默认单 worker（免费 Beginner 套餐限 100 CPU 秒/天、512 MB 磁盘、1 个 Web App、无 SSH，仅适合演示）；如果配置多个 worker，同一个 `X-Session-Id` 的请求会被分到
  不同进程、会话被拆分，需要单进程、粘性会话或外置存储——当前没有跨 worker 共享。
- POST 请求体上限 64 KB：WSGI 层在读取前按 `Content-Length` 检查，超过 `MAX_BODY_BYTES`
  时不整包读入内存，直接交给 web.py 返回 400。
- 别用免费号跑真实业务流量；这里有 CSP、`X-Frame-Options` 等基础防护，
  但没有鉴权，任何人都能访问。

---

## 部署后自检

拿到地址后按顺序跑这几条：

```bash
# 1. 服务是否起来
curl https://你的地址/api/health

# 2. 检索是否正常
curl "https://你的地址/api/search?q=奖学金申请需要什么条件&k=3"

# 3. 首页能不能打开
curl -I https://你的地址/
```

期望结果：

- `/api/health` 返回 `{"status":"ok",...}`；装了 pypdf 时 `"pdf":true`，完全零依赖部署时为 `false`
- 第 2 条返回 3 条结果，带 `score` 和 `source`；换成库外问题（如“图书馆几点开门”）时也会返回低分结果但 `confidence` 为 `none`，用于验证拒答链路
- 第 3 条返回 200

> `/api/ask` 在没配 `CAMPUS_RAG_API_KEY` 时会返回 **503
> `{"error": "未配置大模型 API，当前仅支持检索模式"}`**——这是设计如此，
> 不是部署失败。配置密钥后才会返回 AI 回答。

---

## 把示例数据换成真实手册

部署后知识库还是 `data/` 里的示例文本。换成你学校的真文档：

```bash
# 1. 把手册放进 data/（支持 txt / md / docx / pdf）
# 2. 本地验证能解析
python main.py "奖学金申请条件" --hybrid

# 3. 提交推送，平台会自动重新部署
git add data/
git commit -m "docs: 替换为学校真实学生手册"
git push
```

> 扫描件 PDF 没有文字层，会提示需要 OCR。先用 OCR 工具（比如 Adobe、
> 微信截图识字、或 `tesseract`）转成文本再放进去。

---

## 安全须知

公开到公网前确认这几点：

- [ ] **API Key 只在环境变量里**，`git log` 里搜不到
- [ ] `data/` 里的文档**可以公开**（别把内部文件传上去）
- [ ] 平台给的 HTTPS 域名够用，不要自己关掉 TLS
- [ ] 免费实例没有鉴权，任何人都能访问——演示完可以暂停服务
- [ ] `http.server` 只适合演示级流量，不要用来承载真实业务

---

## 常见问题

**Q：隧道地址打开是 502 `no tunnel`？**
目标写成了 `localhost`。改成 `127.0.0.1`（见方案 A 的说明）。

**Q：隧道地址 DNS 都不解析？**
`localhost.run` 的免费地址是即时生成的，偶尔要等十几秒才生效；
如果一直不解析，就是隧道进程已经断了，重开一个。

**Q：部署后 502 / 服务起不来？**
看平台日志。最常见的原因是 `PORT` 没被正确读取——确认没有手动传
`--port`，代码会自动用环境变量。

**Q：健康检查一直失败？**
确认 Health Check Path 是 `/api/health`（不是 `/`）。

**Q：冷启动太慢？**
LSA 索引构建约 0.14~0.17 秒（视机器而定），主要慢在平台拉起容器。可以加一层磁盘缓存，
命令里带上 `--cache-dir .cache`（仅 `--hybrid` 生效）；平台临时盘在重启后
可能被清空，清空了也只是退回复算，不会报错。

**Q：想读 PDF 但没装 pypdf？**
Build Command 用 `pip install -r requirements-cloud.txt`，
或确认平台已安装该依赖。`/api/health` 里的 `pdf` 字段会告诉你状态。
