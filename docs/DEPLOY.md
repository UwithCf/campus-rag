# 部署清单 · campus-rag

项目本身只依赖 Python 3.12+（3.10 已于 2026-10 停止支持），不需要数据库和前端构建。要让别人通过链接访问，建议按下面的方式放到一台 Linux 云服务器上，并用反向代理加一层鉴权。

> 当前 `http.server` 没有登录、限流和 HTTPS。**不要直接把 8000 端口暴露到公网**，也不要把 API Key 写进仓库、截图或日志。

## 1. 准备

- 一台 1 核 1G 以上的 Linux 云服务器（Ubuntu 22.04 / Debian 12 均可）
- Python 3.12+
- 一个域名（可选；没有域名也可以先用 IP + 非默认端口）
- 大模型 API Key（智谱免费模型即可；2026-12-15 核对为 `glm-4.7-flash`，以官方模型页为准）

```bash
sudo apt update
sudo apt install -y python3 python3-venv git caddy
```

项目没有第三方 Python 依赖，`venv` 只是为了隔离运行环境，也可以不用。

## 2. 拉取代码

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin campus
sudo -u campus git clone https://gitee.com/shi-yuanxiang/campus-rag.git /opt/campus-rag
sudo -u campus python3 -m venv /opt/campus-rag/.venv
```

## 3. 配置环境变量

创建 `/etc/campus-rag.env`，权限设为 600：

```bash
sudo tee /etc/campus-rag.env >/dev/null <<'EOF'
CAMPUS_RAG_BASE_URL=https://open.bigmodel.cn/api/paas/v4
CAMPUS_RAG_API_KEY=替换成你的密钥
CAMPUS_RAG_MODEL=glm-4.7-flash
EOF

sudo chown root:root /etc/campus-rag.env
sudo chmod 600 /etc/campus-rag.env
```

## 4. systemd 服务

创建 `/etc/systemd/system/campus-rag.service`：

```ini
[Unit]
Description=campus-rag
After=network.target

[Service]
Type=simple
User=campus
Group=campus
WorkingDirectory=/opt/campus-rag
EnvironmentFile=/etc/campus-rag.env
ExecStart=/opt/campus-rag/.venv/bin/python main.py --web --hybrid --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=3

# 基本加固
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/opt/campus-rag

[Install]
WantedBy=multi-user.target
```

启动并检查：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now campus-rag
sudo systemctl status campus-rag
curl http://127.0.0.1:8000/api/health
```

服务只监听 `127.0.0.1`，由反向代理对外提供访问。

## 5. 反向代理（Caddy，推荐）

Caddy 会自动申请 HTTPS 证书。如果发行版自带的源里没有 `caddy`，按 [Caddy 官方文档](https://caddyserver.com/docs/install) 添加仓库，或直接使用第 6 节的 Nginx。

编辑 `/etc/caddy/Caddyfile`：

```caddyfile
rag.example.com {
    encode gzip

    basic_auth {
        # 用 `caddy hash-password --plaintext 你的密码` 生成
        student $2a$14$替换成哈希
    }

    reverse_proxy 127.0.0.1:8000
}
```

```bash
sudo systemctl reload caddy
```

> Caddy 2.8+ 的指令名是 `basic_auth`；更老的版本写作 `basicauth`。

没有域名时，可以监听 IP + 端口，但**务必保留 basic_auth**：

```caddyfile
:8080 {
    basic_auth {
        student $2a$14$替换成哈希
    }
    reverse_proxy 127.0.0.1:8000
}
```

## 6. Nginx 方案（可选）

如果服务器已经装了 Nginx：

```nginx
server {
    listen 80;
    server_name rag.example.com;

    auth_basic "campus-rag";
    auth_basic_user_file /etc/nginx/.htpasswd;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # AI 回答可能较慢，适当放宽超时
        proxy_read_timeout 90s;
    }
}
```

```bash
sudo apt install -y apache2-utils
sudo htpasswd -c /etc/nginx/.htpasswd student
sudo nginx -t && sudo systemctl reload nginx
```

HTTPS 用 `certbot --nginx` 申请证书。

## 7. Windows 内网演示

如果只是让同一个 Wi-Fi 下的同学访问：

```powershell
python main.py --web --hybrid --host 0.0.0.0 --port 8000
```

然后放行防火墙端口，访问 `http://你的内网IP:8000`。这仍然没有鉴权，只适合可信内网。

## 8. 上线检查清单

- [ ] API Key 只在 `/etc/campus-rag.env`，权限 600，未提交到 Git
- [ ] 服务监听 `127.0.0.1`，公网只经过反向代理
- [ ] 反向代理开启 Basic Auth 或接入统一登录
- [ ] 开启 HTTPS（Caddy 自动，Nginx 用 certbot）
- [ ] 确认 `/api/ask` 的超时时间足够（大模型可能 10–60 秒）
- [ ] 日志不打印 API Key、请求头或完整回答
- [ ] 限制请求体大小和问题长度（代码已限制 64 KB / 500 字）
- [ ] 定期更新系统包和 Python 补丁
- [ ] 知识库文档已确认可公开，移除内部通知和个人信息

## 9. 常见问题

**启动时报“在 data 下没有找到文档”**
确认 `WorkingDirectory` 正确，`data/` 里有 `.txt` / `.md` / `.docx`。

**页面能打开，但 AI 标签是灰的**
说明 `CAMPUS_RAG_*` 没被服务读到。用 `systemctl show campus-rag -p Environment` 检查，或重启服务。

**AI 回答 502 / 超时**
检查服务器能否访问 `open.bigmodel.cn`，以及模型是否限流。可以确认模型名是否为当前可用版本（2026-12 为 `glm-4.7-flash`，以智谱官方模型页为准）。

**Gitee Pages 能部署吗？**
不能。Gitee Pages 只能托管静态页面，这个项目需要运行 Python 后端。

## 10. 更新代码

```bash
sudo -u campus git -C /opt/campus-rag pull --ff-only
sudo systemctl restart campus-rag
```

更新前先跑一遍测试：

```bash
cd /opt/campus-rag
sudo -u campus .venv/bin/python -m unittest discover -s tests
```
