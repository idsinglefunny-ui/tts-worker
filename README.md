# TTS Worker

多源 TTS Worker 集合，支持从多个后端并行获取任务。

## 目录结构

```
tts-worker/
├── voxcpm/          # VoxCPM TTS Worker
└── index-tts/       # IndexTTS2 TTS Worker（待添加）
```

## 各 Worker 说明

### VoxCPM (`voxcpm/`)

基于 [OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM) 的多源 Worker。

### IndexTTS (`index-tts/`)

基于 IndexTTS2 的多源 Worker。

## 通用特性

1. **多源获取** — 支持从多个 backend-url 并行获取任务
2. **懒加载** — 有任务时才加载模型
3. **自动卸载** — 30 分钟无任务自动卸载模型释放显存
4. **异步上传** — 合成完成后异步上传结果，不阻塞主循环

## API 接口

所有 Worker 共享相同的 API 协议：

| 接口 | 方法 | 用途 |
|------|------|------|
| `/tts/worker/fetch?provider=<provider>` | GET | 拉取任务 |
| `/tts/worker/start` | POST | 上报开始处理 |
| `/tts/worker/heartbeat` | POST | 心跳 |
| `/tts/worker/complete` | POST(multipart) | 提交结果 |

## 本地部署

每个 Worker 子目录是纯脚本，需要先在本地创建 uv 环境：

```bash
cd voxcpm/

# 初始化 uv 项目（首次）
uv init --no-readme
uv add voxcpm requests pyyaml psutil soundfile numpy matplotlib

# 如果需要使用本地 voxcpm 源码（开发模式）：
# 编辑 pyproject.toml，添加：
# [tool.uv.sources]
# voxcpm = { path = "/path/to/VoxCPM", editable = true }

# 启动
uv run worker_multi.py --config worker_multi.yaml
# 或使用 bat 脚本（自动重启）
run_multi.bat
```
