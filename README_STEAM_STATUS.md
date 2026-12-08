# Steam *Twilight Struggle* 自动控制驱动 — 当前进度与状态备忘 (Windows + WSL2)

> 本文件记录了 `alpha-struggle` 在 **Windows 11 + WSL2 Ubuntu 24.04** 上控制 Steam Playdek 版 *Twilight Struggle* 的完整架构、已完成修复、实测状态、启动命令与后续待办，方便随时断点续作。

---

## 1. 当前架构总览

Windows 本机未安装 MSVC/CMake，且 Steam 游戏窗口运行在 Windows 交互式桌面，因此采用**跨进程双环境架构**：

```text
[WSL2 Ubuntu 24.04 (~/.venvs/alpha-struggle, Python 3.12)]
  ├─ C++20 ts_engine.cpython-312-x86_64-linux-gnu.so (Clang-19 + Ninja 编译)
  ├─ PyTorch CPU + DeepStruggle 1573 Elo 权重 (hf:e81_b6_1573)
  └─ scripts/shadow_engine_server.py  ── HTTP JSON RPC ──▶ 127.0.0.1:8771
                                                              ▲
                                                              │
[Windows 本机 (.venv, Python 3.11, 用户交互式桌面)]             │
  ├─ scripts/steam_passplay.py        ── HTTP 控制面 ───▶ 127.0.0.1:8770
  │    ├─ PrintWindow(PW_RENDERFULLCONTENT) 无遮挡后台截屏
  │    ├─ AutoFocus + PyAutoGUI 校准鼠标点击
  │    └─ configs/steam_layout_win.json (1024×768 全欧视野 8 锚点校准)
  └─ 自动驾驶脚本 (任选一种模式):
       ├─ scripts/auto_play_steam.py    : Pass & Play (热桌双 AI 自博弈)
       └─ scripts/play_vs_steam_ai.py   : US (1573 Elo) 对战 Steam 内置 USSR AI
```

---

## 2. 本次新增与修改文件清单

### 新增文件
| 文件 | 用途 |
| :--- | :--- |
| `alpha_struggle/steam_bridge/playdek_ui.py` | Playdek 通用视觉/事件解析层：顶部 HUD 实时 **VP / DEFCON / Turn / AR** 读取（DEFCON 像素识别 <0.1ms）、`detect_camera_dy` 地图镜头漂移自动补偿（解决弹窗后镜头回弹 `-0.070` 导致 `Special Relationship` 点偏）、双浮动卡识别与事件候选国映射、12 类弹窗分类、2 骰子识别、分支/DEFCON/地区按钮匹配 |
| `scripts/import_steam_state.py` | **断电续传 / 残局直导**：直接从 Steam 画面读取 Turn/AR/VP/DEFCON/中国牌/美方手牌与全图 84 国影响力并注入 `:8771`，支持任意中盘无缝接管 |
| `scripts/shadow_engine_server.py` | WSL2 侧 HTTP JSON RPC 服务（`:8771`），托管 `ShadowEngineBridge`（支持 `/health`、`/reset`、`/waiting_for_die_roll`、`/sync_observed_hand`（含 `mark_known` 明牌）、`/propose_action`、`/commit_action`、`/commit_die_roll`、`/ensure_card_in_hand`、`/legal_actions`、`/sync_scalars`、`/import_board_state`、`/save_checkpoint`、`/load_checkpoint`、`/summary`），默认每步自动持久化 `cache/shadow_checkpoint.json` 断电续传 |
| `scripts/start_steam_passplay.ps1` | Windows 一键启动脚本：自动清理旧 `steam_passplay.py`、拉起或复用 WSL2 `:8771` 引擎、在交互式桌面启动 `:8770` 视觉驱动并打开 HUD |
| `scripts/auto_play_steam.py` | **Pass & Play（热桌双 AI）** 自动驾驶主循环，含 Playdek 全弹窗识别、蓝/红 `PLAYER HAND` 视角锁、HSV 轮廓空洞骰子点数识别、TURBO 批量落点 |
| `scripts/play_vs_steam_ai.py` | **US (1573 Elo) vs Steam 内置 AI (USSR)** 对战脚本，自动读取右侧弹窗与底部 Game Log 重放苏联 AI 行动、处理对手事件触发弹窗与 `TURN_CLEANUP` |
| `configs/steam_layout_win.json` | 1024×768「全欧可见视野（点击一次 `Eu` 再点回）」下的 8 锚点仿射校准配置与 Playdek ROI 坐标 |

### 修改文件
| 文件 | 关键改动 |
| :--- | :--- |
| `alpha_struggle/steam_bridge/window_io.py` | `WindowRect` 增加 `hwnd`；优先使用 Win32 `PrintWindow(PW_RENDERFULLCONTENT=2)` 实现**窗口被遮挡也能清晰截屏**；点击前 `focus_window` 自动激活且前台免等待；`move_duration` 降至 `0.03s` |
| `alpha_struggle/steam_bridge/shadow_sync.py` | 延迟导入 `torch` / `ts_engine`（Windows 侧无需装 PyTorch 即可跑视觉测试）；支持 `hf:<rung_id>` 与 `DeepStruggle LadderNet` 权重；新增 `RemoteShadowEngineBridge` HTTP 代理、`ensure_card_in_hand()`、`legal_actions()` |
| `alpha_struggle/steam_bridge/calibration.py` | 修复默认 4 角锚点国家 ID（原 `[0, 48, 73, 52]` 误指非四角国家 → 修正为 `[0, 45, 82, 41]`：Canada / Japan / Argentina / Australia） |
| `alpha_struggle/steam_bridge/perception.py` | 修复 `parse_die_rolls_from_text` 正则（增加 `(?!\s*[-–])` 负向前瞻），防止太空竞赛规则文本 `"Roll 1-3"` 被误识为骰子点数 `1` |
| `scripts/steam_passplay.py` | 支持 `--engine-url` 连接 WSL2 远程引擎；新增 `/api/raw_frame.jpg`、`/api/ocr_full`、`/api/focus`、`/api/click_norm`、`/api/update_profile`；`SafeActuator` 默认 `click_delay` 由 `0.30s` 降至 `0.06s` |

### 本地环境产物（不入库）
- WSL2 虚拟环境：`~/.venvs/alpha-struggle`（Python 3.12 + `torch==2.15.0+cpu` + `nanobind` + `clang-19` userspace）
- 已编译引擎：`external/DeepStruggle/build/release/ts_engine.cpython-312-x86_64-linux-gnu.so`
- 权重缓存：`cache/hf_ladder/_models__E8.1-A8-R132-S45@11160M+(S45,46,47)@11520..11600M.pt`（`hf:e81_b6_1573`，5.99 MB）
- Windows 虚拟环境：`.venv`（Python 3.11 + `mss`, `pillow`, `opencv-python-headless`, `pyautogui`, `rapidocr-onnxruntime`, `pytest`）

---

## 3. 已验证能力与已修复的核心问题

1. **无遮挡后台截屏 + 极速点击**：`PrintWindow` 解决了浏览器/编辑器盖住游戏时 `mss` 截黑或截错窗口的问题；TURBO 批量 `POINT_NODE` 落点速度达 ~22–25 步/分钟。
2. **全 84 国可达视野**：Steam 默认开局视野中北欧 4 国（Norway / Denmark / Sweden / Finland）被顶部 HUD 遮挡；先点右下角 `Eu` `(0.975, 0.840)` 再点回后，地图下移 `+0.070`，84 国全部直接可点，已固化到 `configs/steam_layout_win.json`。
3. **Playdek 精确 UI 坐标与控件识别 (1024×768)**：
   - 右侧发光确认圆钮（`Commit Your Decision` / `Roll Die` / `Result Summary` 对勾 / `SCORING REGION` / `SPACE RACE`）：`(0.960, 0.420)`
   - 右下彩色横幅按钮（`Continue` / `Done Removing`）：`(0.923, 0.727)`
   - Pass & Play 换手黑幕 `(Click to continue)`：点击屏幕中心 `(0.50, 0.50)`
   - 浮动事件/点数卡：`(0.790, 0.750)`（双卡并列如 `Five Year Plan` + `CIA Created` 时第二张在 `(0.838, 0.750)`）
   - 当前屏幕阵营锁（`_get_screen_side`）：通过 `PLAYER HAND` 标签 `[0.06..0.21, 0.785..0.815]` 的实心蓝（US）/实心红（USSR）严格防跨阵营误点
4. **OpenCV HSV 轮廓空洞骰子点数识别**：`_count_playdek_die_pips` 同时支持政变/战争骰子 ROI `(0.730, 0.428, 0.810, 0.530)` 与太空竞赛骰子 ROI `(0.838, 0.585, 0.892, 0.656)`，已单测验证 1–6 点准确读取。
5. **误点底部 Game Log / Turn 栏防护**：所有手牌点击强制 `cy = min(cy, 0.888)`，杜绝记分牌等低位文字把鼠标点进底部 Turn/Log 栏。
6. **地图文字防误匹配**：`_safe_match_card` 要求所有 Scoring 卡匹配必须包含字面 `"scoring"` 且弹窗背景偏暗（均值 `<= 68`），避免地图上 `"South East Asia"` 被误识为 `Southeast Asia Scoring`。
7. **回合切换自动推进**：自动提交引擎内部 `TURN_CLEANUP`（牌堆洗牌）并在 Turn 2 自动重新识别同步 8 张新手牌。

---

## 4. 当前实测进度与已知限制（如实记录）

### 实测里程碑
- **Windows 单元测试**：`pytest -v -k "not shadow_engine" tests\test_steam_bridge.py` → **3 passed**。
- **Pass & Play 模式 (`auto_play_steam.py`)**：连续无人值守跑通 56 步（Turn 1 开局布置 → 头条 → AR1 意大利政变骰 5 → AR2 泰国政变骰 6 → AR3 → AR4 东欧剧变）。
- **US vs Steam 内置 AI 模式 (`play_vs_steam_ai.py`)**：完整打通 **Turn 1 全部流程**（Setup、头条 `Containment*` vs `Nasser*`、AR1–AR6、Turn 1→2 自动换回合同步 8 张新手牌、Turn 2 头条 `Defectors` 取消 `Olympic Games`、AR1–AR2 `Nuclear Test Ban`），Steam 实局推进至 **Turn 2 AR2，US +9 VP，DEFCON 5**。

### 尚未解决的已知问题（后续优先项）
1. **已大幅缓解：`vs Steam AI` 模式的事件卡顿与 VP/DEFCON 漂移**：
   - 已上线顶部 HUD 实时 **VP / DEFCON / Turn / AR** 同步（`/sync_scalars`），彻底杜绝因早期日志偏差导致影子提前 `VP=20` 误判结束。
   - 已覆盖 12 类 Playdek 事件弹窗（`DEFCON CHANGE`、`View Opponent's Hand`、政变/战争/调整/太空/记分/奥运会/峰会/泥潭/回合总结等）、双浮动卡自动定位（如 `Five Year Plan` 触发 `CIA Created*`）、`branch`/`defcon`/`region`/事件内弃牌动作以及缺牌自动重新同步手牌。
   - 仍待实盘整局验证（新开一局 US vs Steam AI 跑完 10 回合或正常终局）。
2. **`steam_passplay.py` 延迟参数生效**：已将 `SafeActuator.click_delay` 从 `0.30s` 降至 `0.06s`，**重启一次 `scripts/start_steam_passplay.ps1`** 后即可生效提速。
3. **内置 Web HUD `Start Auto` 按钮整合**：当前最完整的 Playdek 状态机位于独立脚本 `scripts/auto_play_steam.py` 与 `scripts/play_vs_steam_ai.py`，尚未回迁合并进 `scripts/steam_passplay.py` 网页端自带的 `Start Auto` 按钮中。

---

## 5. 快速启动与复现步骤

### 第一步：在 Windows 交互式 PowerShell 启动桥接服务（只需执行一次）
```powershell
cd C:\Users\wdlct\.gemini\antigravity\scratch\alpha-struggle
.\scripts\start_steam_passplay.ps1
```
> 若要切换模型权重（例如训练好的 `AlphaStruggle v2`），传入 `-Checkpoint` 参数即可：
> ```powershell
> .\scripts\start_steam_passplay.ps1 -Checkpoint "runs/h100_v2/latest.pt"
> ```

### 第二步：准备 Steam 游戏窗口
1. 打开 Steam *Twilight Struggle*（窗口化 `1024×768`），开一局 **Pass & Play**（热桌）或 **vs AI（己方选 US，AI 选 USSR）**。
2. 进局后点击右下角 **`Eu`** 按钮一次再点回一次（让北欧 4 国完整露出，匹配 `configs/steam_layout_win.json`）。
3. 在浏览器 HUD (`http://127.0.0.1:8770`) 点击 **Detect Window** 确认检测到窗口（默认自动加载校准配置）。

### 第三步：运行自动驾驶脚本

- **模式 A：US (1573 Elo) 对战 Steam 内置 USSR AI**
  ```powershell
  .\.venv\Scripts\python.exe scripts\play_vs_steam_ai.py --hud-url http://127.0.0.1:8770 --engine-url http://127.0.0.1:8771 --max-steps 800
  ```

- **模式 B：Pass & Play 热桌双 AI 自博弈（100% 状态精确同步）**
  ```powershell
  .\.venv\Scripts\python.exe scripts\auto_play_steam.py --url http://127.0.0.1:8770 --max-actions 300 --step-delay 0.5
  ```

- **模式 C：纯引擎高速可视化播报（不依赖 Steam，浏览器直看 `:8765`）**
  ```bash
  # 在 WSL2 中运行
  cd /mnt/c/Users/wdlct/.gemini/antigravity/scratch/alpha-struggle
  ~/.venvs/alpha-struggle/bin/python scripts/live_arena.py --checkpoint hf:e81_b6_1573 --port 8765 --device cpu
  ```
