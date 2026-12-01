# Industrial Agent

面向工业分拣装箱场景的受限自主智能体原型。项目使用 **LangGraph** 编排单步控制流程，将自然语言任务转换为经过场景接地的机器人动作，并通过 Unity、ROS/MoveIt 和执行反馈形成闭环。

> 核心原则：大模型负责理解与候选生成，系统负责场景校验、动作授权和结果验证；模型不能直接控制机器人。

![Industrial Agent Architecture](assets/industrial_agent_framework_ppt_final_16x9.png)

## 项目亮点

- **LangGraph 单步控制**：决策、审查、策略校验、执行、验证和失败修复均为显式节点。
- **模型与执行权分离**：LLM 输出必须经过严格 Schema、场景接地和动作白名单。
- **确定性安全边界**：物体不存在、格位越界、槽位占用或动作未注册时拒绝执行。
- **完整反馈闭环**：Unity 返回场景事实，验证器区分命令成功、状态验证和物理验证。
- **可观测 Runtime**：保留决策原因、动作日志、执行结果、验证证据和图节点 trace。
- **工业通信适配**：保持 WebSocket `q8.1`，通过 `task_id + step_id` 关联命令结果。

## 技术挑战与解决方式

| 技术挑战 | 解决方案 |
| --- | --- |
| 大模型可能生成不存在的物体或格位 | 使用 Pydantic 严格 Schema、确定性语义合并和场景 Grounding |
| 一次性长计划容易建立在过期场景上 | 每个动作重新读取 `WorldState`，执行后更新并验证 |
| 工具返回成功不等于物理任务完成 | `StepVerifier` 区分命令、状态和物理证据 |
| Agent 失败后可能无限重试 | 失败动作签名、连续失败上限、无进展上限和安全停止 |
| LLM 可能绕过工业控制边界 | `SemanticCritic` + `PolicyEngine` + 工具白名单强制执行 |
| 异步 Unity 回执容易错配 | 使用 `task_id + step_id` 和 `scene_revision` 关联结果 |

## 系统架构

```text
Web / CLI / 语音
        |
        v
IndustrialAgent
        |
        v
语义理解与规划
NLU -> 严格语义目标 -> 场景接地 -> 任务计划
        |
        v
LangGraph 单步控制图
Decision -> Critic -> Policy -> Execute -> Verify
                                  |          |
                                  |          +----> Reflect -> Decision
                                  |
                                  v
                        ActionExecutor
                                  |
                                  v
                        UnityBridge / WebSocket q8.1
                                  |
                                  v
                         Unity / ROS / MoveIt
                                  |
                                  v
                     场景快照 + 关键帧反馈
```

## 核心设计

### 1. 受限自主

Agent 可以在动作白名单、有效场景和既定预算内自主选择动作与修正方案，但不能替代硬件急停、安全门或 PLC。

### 2. 单步状态闭环

```text
读取 WorldState
-> 选择下一步
-> 语义审查
-> 策略校验
-> 执行一个动作
-> 更新场景状态
-> 验证结果
-> 继续 / 修正 / 停止
```

最小决策单元是一个经过验证的动作，而不是一次不可追踪的长计划。

### 3. LangGraph 管流程，自研组件管工业边界

- LangGraph：节点编排、条件分支、Checkpoint 和生命周期状态。
- 自研语义层：目标编译、多轮上下文、场景物体与格位接地。
- 自研控制层：动作白名单、失败签名和终止预算。
- 自研验证层：场景结果、关键帧和证据等级。
- Unity/ROS：场景事实、轨迹规划和物理执行。

### 4. 双执行模式

- 默认：LangGraph 单步工业控制图。
- 回退：LangGraph 初始化失败时直接使用 `AgentRuntime`。

## 仓库结构

```text
.
├── main.py                          CLI 与整体任务入口
├── web_server.py                    Web 控制台
├── config.example.yaml              无密钥示例配置
├── src/
│   ├── runtime/
│   │   ├── control_graph.py         LangGraph 单步控制图
│   │   ├── runtime.py               直接 Runtime 回退
│   │   ├── policy.py                动作与参数策略校验
│   │   ├── verifier.py              步骤结果验证
│   │   └── semantics/               目标编译、接地与语义审查
│   ├── tools/                       Unity 工具注册与执行适配
│   ├── simulation/                  WebSocket、关键帧与视觉检查
│   ├── database/                    任务与执行记录
│   └── speech_asr.py               语音输入
├── memory/                          短期与长期经验记忆
├── prompts/                         LLM Prompt
├── tests/                           单元测试
├── web/                             Web 页面
└── assets/                          公开架构图
```

公开仓库不包含 Agent 的 Unity/ROS 交付目录、真实配置、运行记忆和抓拍图像。

## 技术栈

- Python 3.10+
- LangGraph 1.x
- OpenAI-compatible API / DeepSeek / GLM-4V
- Pydantic 2
- Flask
- WebSocket
- SQLAlchemy
- Unity 数字孪生
- ROS Noetic / MoveIt

## 快速开始

### 1. 安装依赖

```powershell
python -m pip install -r requirements.txt
```

开发和图表生成依赖：

```powershell
python -m pip install -r requirements-dev.txt
```

### 2. 创建本地配置

```powershell
Copy-Item config.example.yaml config.yaml
```

`config.yaml` 已被 `.gitignore` 排除。

### 3. 配置环境变量

```powershell
$env:DEEPSEEK_API_KEY = "..."
$env:ZHIPU_API_KEY = "..."
$env:BAIDU_API_KEY = "..."
$env:BAIDU_SECRET_KEY = "..."
$env:AGENT_TOKEN = "replace-with-a-strong-random-token"
```

支持的主要变量：

| 变量 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 任务理解、规划和反思 |
| `OPENAI_API_KEY` | OpenAI-compatible 模型 |
| `OPENAI_BASE_URL` | 模型服务地址 |
| `ZHIPU_API_KEY` | 关键帧视觉检查 |
| `BAIDU_API_KEY` | 语音识别 |
| `BAIDU_SECRET_KEY` | 百度语音 Secret |
| `AGENT_TOKEN` | Unity WebSocket 握手 |
| `AGENT_CONFIG` | 指定配置文件路径 |

### 4. 运行

离线规则模式：

```powershell
python main.py
```

LLM 模式：

```powershell
python main.py --llm
```

连接 Unity：

```powershell
python main.py --llm --unity
```

Web 控制台：

```powershell
python web_server.py
```

## 测试

```powershell
python -m unittest discover -s tests -v
python -m ruff check main.py src memory web_server.py tests --exclude src/simulation
```

Unity WebSocket 自测：

```powershell
python src/simulation/agent_ws_server.py --self-test
```

测试覆盖正常动作循环、语义修正、策略拒绝、失败恢复、重复任务隔离和配置密钥读取。

## 当前边界

这是一个受控环境下的工程原型，不是可直接无人值守运行的工业产品。

- Checkpoint 当前为进程内实现，不提供跨进程恢复。
- 尚未完成真实 Unity/ROS 全量长时间回归。
- 尚未实现正式的人工审批、RBAC 和多机器人并发调度。
- 需要独立硬件急停、安全门和现场安全控制器。

## 公开仓库说明

以下内容通过 `.gitignore` 排除：

- API Key、Token 和本地配置
- 运行记忆、抓拍和数据库
- Unity 构建产物
- 大型 PPT、Word 和 PDF
- 缓存与临时文件

## License

当前仓库未声明开源许可证。公开或允许第三方使用前，请由项目所有者选择并添加合适的 License。
