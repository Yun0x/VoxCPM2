# VoxCPM2 本地语音生成工具

## 1. 项目说明

这是一个 Windows 本地运行的 VoxCPM2 语音生成 / 声音克隆工具。后端使用 FastAPI，前端使用原生 HTML、CSS、JavaScript，不需要 Vue、React、npm、数据库、账号系统、Docker、CUDA、vLLM 或 Nano-vLLM。

默认只监听本机地址：

```powershell
127.0.0.1:8808
```

官方项目与文档：

- OpenBMB/VoxCPM: https://github.com/OpenBMB/VoxCPM
- VoxCPM 文档: https://voxcpm.readthedocs.io/

## 2. 适用场景

- 短文本普通语音生成。
- 使用参考音频做本地声音克隆。
- 使用参考音频和逐字稿做高保真克隆。
- 本机学习、测试和个人授权音色实验。

不适合：

- 实时对话。
- 批量长文本生成。
- 高并发服务。
- 公网部署。

## 3. 我的机器配置说明

目标机器：

- CPU：Intel i5-14600KF
- GPU：没有独立显卡
- 系统：Windows
- 项目目录：`D:\Code\python\VoxCPM2`
- 推荐 Python：3.10

## 4. 为什么使用 CPU-only

这台机器没有独立显卡，所以本项目明确使用 CPU：

- 模型加载显式 `device="cpu"`。
- 禁用 `optimize`。
- 不加载 denoiser。
- 不使用 CUDA、vLLM、Nano-vLLM、Docker。
- 生成请求用锁串行执行，同一时间只允许一个任务生成。

CPU 推理很慢是正常现象。第一次生成还会下载 VoxCPM2 模型，需要等待。

## 5. 目录结构

```text
D:\Code\python\VoxCPM2
├─ app.py
├─ requirements.txt
├─ README.md
├─ static
│  └─ index.html
├─ outputs
├─ references
├─ temp
└─ .venv
```

说明：

- `app.py`：FastAPI 后端。
- `static/index.html`：本地 Web 页面。
- `outputs`：生成后的 wav 文件。
- `references`：上传音频转成 16kHz mono wav 后保存的位置。
- `temp`：上传原文件或中间临时文件。
- `.venv`：项目专用虚拟环境。

## 6. 创建虚拟环境

不要直接运行 `pip install`。必须先创建并激活 `.venv`，所有依赖都安装到虚拟环境里。

### CMD

```cmd
mkdir D:\Code\python\VoxCPM2
cd /d D:\Code\python\VoxCPM2
py -3.10 -m venv .venv
```

如果没有 `py -3.10`：

```cmd
python -m venv .venv
```

### PowerShell

```powershell
mkdir D:\Code\python\VoxCPM2
Set-Location D:\Code\python\VoxCPM2
py -3.10 -m venv .venv
```

如果没有 `py -3.10`：

```powershell
python -m venv .venv
```

## 7. 激活虚拟环境

看到命令行前面出现 `(.venv)` 后，才说明虚拟环境激活成功。

### PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

如果 PowerShell 禁止脚本运行，先临时执行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

然后重新激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

### CMD

```cmd
.venv\Scripts\activate.bat
```

确认当前 Python 来自虚拟环境：

```powershell
where python
python --version
pip --version
```

## 8. 安装 CPU 版 torch

确认已经激活 `.venv`，再执行：

```powershell
python -m pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

不要把 `torch` 写进 `requirements.txt`，也不要直接安装默认 torch，避免误装 CUDA 版本或不匹配版本。

## 9. 安装项目依赖

确认命令行前面仍然有 `(.venv)`，再执行：

```powershell
pip install -r requirements.txt
```

`requirements.txt` 包含：

```text
fastapi
uvicorn
python-multipart
soundfile
numpy
voxcpm
```

## 10. 安装和检查 ffmpeg

克隆模式需要 ffmpeg 把上传音频统一转换为：

- 16kHz
- mono 单声道
- wav

转换逻辑等价于：

```powershell
ffmpeg -y -i input -ac 1 -ar 16000 output.wav
```

安装 ffmpeg 后，需要确认命令行可以执行：

```powershell
ffmpeg -version
```

如果 Windows 找不到 ffmpeg，需要把 ffmpeg 的 `bin` 目录加入 PATH，然后重新打开终端。

## 11. 启动服务

确认已经激活 `.venv`，并且依赖已经安装完成：

```powershell
Set-Location D:\Code\python\VoxCPM2
.\.venv\Scripts\Activate.ps1
uvicorn app:app --host 127.0.0.1 --port 8808
```

不要把 host 改成 `0.0.0.0`。本工具默认只供本机学习测试。

## 12. 打开页面

浏览器打开：

```text
http://127.0.0.1:8808
```

健康检查：

```text
http://127.0.0.1:8808/health
```

## 13. 三种模式说明

### 普通生成 / 声音设计

- 接口：`POST /api/tts`
- 参数：`text`、`control`、`inference_timesteps`
- 如果填写风格控制，会拼接为 `({control}){text}`。
- 适合不上传参考音频的普通 TTS。

### 声音克隆 / 可控克隆

- 接口：`POST /api/clone`
- 参数：`text`、`control`、`reference_audio`、`inference_timesteps`
- 必须上传参考音频。
- 程序会用 ffmpeg 转成 16kHz mono wav 后调用模型。

### 高保真克隆 / 极致克隆

- 接口：`POST /api/ultimate-clone`
- 参数：`text`、`reference_audio`、`prompt_text`、`inference_timesteps`
- 必须上传参考音频。
- 必须填写参考音频逐字稿。
- 高保真克隆模式不使用 `control`。

## 14. 声音范本格式说明

最推荐格式：

- WAV
- 16kHz
- mono 单声道
- 16-bit PCM
- 10～30 秒
- 一个人说话
- 无背景音乐
- 无明显噪音
- 无明显混响
- 正常语速
- 不要喊
- 不要压低嗓子
- 不要离麦克风太远

也允许上传：

- mp3
- m4a
- aac
- flac

程序内部会统一用 ffmpeg 转成 16kHz、mono、wav。

录音示例文案：

```text
你好，这是我的声音参考样本。
今天的天气还不错，我正在测试本地语音克隆效果。
希望生成出来的声音自然、清楚、稳定，不要太夸张。
```

高保真克隆必须填写参考音频逐字稿。普通克隆只需要参考音频，不强制填写逐字稿。

## 15. 常见问题

### CPU 生成很慢

正常。无显卡时建议：

- 目标文本先控制在 50～150 字。
- 推理步数先用 4。
- 同一时间只提交一个任务。

### 第一次生成很慢

正常。第一次请求会下载 VoxCPM2 模型权重。下载完成后，模型会懒加载为全局单例，后续请求不会每次重新加载模型。

### 模型下载失败

检查网络和 Hugging Face 访问情况。后端会返回模型加载失败的明确错误。

### ffmpeg 不存在

安装 ffmpeg，并确认：

```powershell
ffmpeg -version
```

如果仍然失败，把 ffmpeg 的 `bin` 目录加入 Windows PATH。

### PowerShell 无法激活虚拟环境

在当前 PowerShell 窗口临时允许脚本：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

然后重新执行：

```powershell
.\.venv\Scripts\Activate.ps1
```

### 当前已有任务正在生成

后端为了 CPU 稳定性使用串行生成锁。如果已有任务运行，新请求会直接返回：

```json
{
  "success": false,
  "message": "当前已有任务正在生成，请等待完成。"
}
```

## 16. 注意事项

- 所有 `pip install` 命令都必须在 `.venv` 激活后执行。
- 看到命令行前面有 `(.venv)` 才说明虚拟环境激活成功。
- 不要直接在系统 Python 里安装依赖。
- 不要使用 CUDA、vLLM、Nano-vLLM、Docker。
- 不要监听 `0.0.0.0`。
- 不要把服务做成公网访问。
- 生成结果保存到 `outputs`。
- 上传参考音频转码后保存到 `references`。
- 上传原文件或中间文件保存到 `temp`。
- 输出格式统一为 wav。

## 17. 安全声明

- 只能克隆自己或已获得明确授权的声音。
- 不要使用本工具冒充他人。
- 不要用于诈骗、骚扰、违法或误导性内容。
- 不要上传他人隐私音频。
- 本工具默认只监听 `127.0.0.1`，仅供本机学习测试。
- 不要添加公网分享、内网穿透或远程访问功能。
