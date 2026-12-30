# F1 / G2 实验台远程访问

## 局域网一键启动

在仿真主机的 PowerShell 中进入项目目录，按需选择一条启动命令。

```powershell
Set-Location E:\f1_robot_demo\Isaac_Sim
# 实验台 + TCP 实时控制台
.\tools\start_remote_workbench.ps1 -WithTcp

# 仅实验台
.\tools\start_remote_workbench.ps1
```

默认对外只需开放 **TCP 8765**。在同一局域网的电脑上打开终端打印的 `Login` 链接，或打开 `LAN` 地址并输入 `Access token`。以下示例中的 IP 请换成仿真主机的实际地址。

| 页面 | 地址 |
| --- | --- |
| 自动开箱实验台 | `http://192.168.1.20:8765/` |
| TCP 实时控制台 | `http://192.168.1.20:8765/tcp/` |

`-WithTcp` 同时启动 Isaac Sim 和网关。控制台后端仅监听 `127.0.0.1:8012`，由网关转发静态资源、相机、示教下载及 WebSocket。请勿对外开放 8012。只启动实验台时，若本机没有控制台后端，`/tcp/` 会显示启动提示。

若 8765 已有实验台运行，可保留它并使用 `.\tools\start_remote_workbench.ps1 -WithTcp -Port 8876`，访问地址和防火墙规则同步改用 8876。若后端端口也被占用，可另加 `-TcpPort 8112`。`-Python` 可指定其他 Isaac Sim `python.bat` 路径。

直接运行的等价命令如下，二选一即可。

```powershell
& E:\isaac-sim-6.2.0\python.bat -m cap.tcp --remote
& E:\isaac-sim-6.2.0\python.bat monitor.py --remote
```

`monitor.py` 的 `--port` 指网关，`--tcp-port` 指本机后端。`cap.tcp` 沿用 `--monitor-port` 指网关、`--port` 指后端。`--remote` 将网关绑定到 `0.0.0.0`，并强制 TCP 后端使用回环地址。单独指定 `cap.tcp --host` 会改变**未认证**的后端监听地址，请保留默认值。

## Windows 防火墙

脚本只打印提示。需要局域网访问时，先确认当前网络为可信的专用网络，再在管理员 PowerShell 中按需执行以下命令，仅允许 Private 配置文件下的本地子网访问。

```powershell
New-NetFirewallRule -DisplayName 'CaP Studio 8765' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8765 -Profile Private -RemoteAddress LocalSubnet
```

停用此规则可执行 `Disable-NetFirewallRule -DisplayName 'CaP Studio 8765'`。不要把 8765 或 8012 直接映射到公网。普通 HTTP 不加密令牌、画面或控制指令，非可信网络请使用以下加密通道。

## 跨网访问

### Tailscale（推荐）

在两端登录同一受控的 Tailscale 网络，用访问策略仅允许指定设备或用户连接仿真主机的 TCP 8765。在主机上用 `tailscale ip -4` 查看地址。如果只需通过 Tailscale 访问，可仅绑定该地址，避免监听其他网卡。

```powershell
$ip = tailscale ip -4
& E:\isaac-sim-6.2.0\python.bat -m cap.tcp --monitor-host $ip
```

仅启动实验台时使用 `python monitor.py --host $ip`。远端浏览器打开 `http://<Tailscale-IP>:8765/` 或 `/tcp/` 并登录。若主机防火墙阻止连接，请仅对相应的 Tailscale 接口和获准的对端地址放行该端口。

### SSH 本地端口转发

主机已启用可信 SSH 服务时，可以让网关只监听本机。建议在主机上执行以下命令。

```powershell
& E:\isaac-sim-6.2.0\python.bat -m cap.tcp --require-local-auth
```

在客户端执行以下命令并保持 SSH 会话打开。将 `user@sim-host` 换成实际账号和主机。

```sh
ssh -L 8765:127.0.0.1:8765 -N user@sim-host
```

客户端打开 `http://127.0.0.1:8765/` 或 `http://127.0.0.1:8765/tcp/`。无需开放主机的 8765。SSH 转发到达网关时通常是本机直连，因此使用 `--require-local-auth` 让隧道内也必须登录。

### HTTPS 反向代理

建议用 `--require-local-auth` 将网关留在 `127.0.0.1`，由可信代理终止 TLS。对站点根路径和 `/tcp/` 原样转发路径与查询参数，保留外部 `Host`（含非默认端口）和浏览器的 `Origin`，由代理重设 `X-Forwarded-For` 与 `X-Forwarded-Proto: https`。为 `/tcp/ws` 启用 HTTP/1.1 WebSocket 升级并转发 `Upgrade` 和 `Connection`。控制台会自动使用 `wss://`。禁止代理缓存私有页面或记录含令牌的查询串。

## 认证和控制安全

- 默认运行 `python monitor.py` 仅在本机提供免密服务。`--remote` 或指定非回环网关地址会自动开启认证。优先使用 `--auth-token`（脚本 `-Token`）或环境变量 `CAP_AUTH_TOKEN`，否则每次启动随机生成令牌。请使用足够长的随机值，妥善保管终端输出。
- 开启认证后，只有回环来源且不含 `X-Forwarded-For`、`Forwarded`、`CF-Connecting-IP`、`X-Real-IP` 中任一头的请求可免密。`--require-local-auth`（`-RequireLocalAuth`）关闭此例外。`--no-auth`（`-NoAuth`）会让所有可达客户端直接控制仿真，不建议使用。
- 一键登录链接包含令牌，可能留在浏览器历史或代理日志中。登录后网关会去掉地址中的令牌，并写入签名的 `HttpOnly`、`SameSite=Lax` 会话 Cookie，HTTPS 代理下加上 `Secure`。程序可使用 `Authorization: Bearer <令牌>`。所有 POST 和 WebSocket 升级都会检查浏览器发送的来源。
- 结束操作时先释放控制权并关闭控制台标签页，再在实验台点击“退出登录”。退出会清除本浏览器的 Cookie，已建立的 WebSocket 仍需关闭。网关检测到连接断开时立即关闭后端连接，控制台释放租约并取消活动指令。若令牌泄露，请换新令牌并重启网关，使旧 Cookie 失效。
