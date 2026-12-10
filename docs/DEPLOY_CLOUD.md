# 免费云平台部署 · campus-rag

目标：拿到一个能公网访问的 HTTPS 地址，写进简历/作品集。

不需要买服务器，不需要备案。三个平台都免费，选一个即可。项目已经做了
云平台适配（读 `PORT` 环境变量、监听 `0.0.0.0`、处理 SIGTERM），
**不需要改任何代码**。

---

## 前置：推一份到能连的仓库

Render / Railway 拉代码需要公网可达的 Git 仓库。

- **已推 Gitee**：`https://gitee.com/shi-yuanxiang/campus-rag`
  — Render 支持填公开仓库 URL，Gitee 公开仓库通常可用。
- 如果平台拉取失败，把仓库镜像到 GitHub 再用 GitHub 地址。

---

## 方案 A：Render（免费额度 + 自动 HTTPS）

1. 打开 <https://render.com>，用 GitHub 账号注册

   > **注意（2026-12 实测）**：注册本身不用卡，但**建第一个 Web Service 时
   > 必须先在 Billing → Payment Method 添加一张银行卡**，否则创建接口直接
   > 返回 `402 Payment information is required`。免费实例同样要过这道卡墙。
   > 绑卡时会做 **$1 临时授权**（只验证卡，不扣款），Hobby 套餐免费实例
   > 750 小时/月不产生费用。不想绑卡就走方案 B / C。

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
   CAMPUS_RAG_MODEL    = glm-4.5-flash
   ```

   > 密钥只放平台的环境变量里，**不要写进仓库**。

6. Create Web Service → 等 2~3 分钟 → 拿到 `https://xxx.onrender.com`

免费实例的限制（写进文档是为了不让你面试时被问懵）：

- **15 分钟无访问会休眠**，下次访问要冷启动约 30~60 秒
- 每月 750 小时运行额度
- 演示前先自己访问一次"预热"

---

## 方案 B：Railway（免费额度，部署更快）

1. <https://railway.app> 注册
2. **New Project → Deploy from GitHub repo**
3. Railway 会自动识别仓库里的 `Procfile` 和 `requirements-cloud.txt`
4. **Variables** 里加 `CAMPUS_RAG_*`（同方案 A）
5. **Settings → Networking → Generate Domain** 拿公网地址

免费额度按小时计算，用完会停；适合短期演示。

---

## 方案 C：Koyeb（免费一个实例）

1. <https://koyeb.com> 注册
2. **Create Service → GitHub**
3. Run command：`python main.py --web --hybrid`
4. 实例类型选 `Free`，Open HTTP port 会自动注入
5. 部署完给一个 `https://xxx.koyeb.app`

---

## 部署后自检

拿到地址后按顺序跑这四条：

```bash
# 1. 服务是否起来
curl https://你的地址/api/health

# 2. 检索是否正常（应返回 confidence: high）
curl "https://你的地址/api/search?q=奖学金&k=2"

# 3. 库外问题是否被标成资料不足
curl "https://你的地址/api/search?q=图书馆几点关门&k=2"

# 4. 首页能不能打开
curl -I https://你的地址/
```

期望结果：

- `/api/health` 返回 `{"status":"ok",...,"pdf":true}`
- 第 2 条 `confidence` 是 `high`
- 第 3 条 `confidence` 是 `none`，`confidence_label` 是"资料不足"
- 第 4 条返回 200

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

**Q：部署后 502 / 服务起不来？**
看平台日志。最常见的原因是 `PORT` 没被正确读取——确认没有手动传
`--port`，代码会自动用环境变量。

**Q：健康检查一直失败？**
确认 Health Check Path 是 `/api/health`（不是 `/`）。

**Q：冷启动太慢？**
LSA 索引构建约 0.2 秒，主要慢在平台拉起容器。可以加一层磁盘缓存
（项目已支持：给 `HybridSearchEngine` 传 `cache_dir`）。

**Q：想读 PDF 但没装 pypdf？**
Build Command 用 `pip install -r requirements-cloud.txt`，
或确认平台已安装该依赖。`/api/health` 里的 `pdf` 字段会告诉你状态。
