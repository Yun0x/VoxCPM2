import logging
import os
import shutil
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

APP_TITLE = "VoxCPM2 本地语音生成工具"
MODEL_ID = "openbmb/VoxCPM2"
DEVICE = "cpu"
CFG_VALUE = 2.0
ALLOWED_TIMESTEPS = {4, 6, 8, 10}
DEFAULT_TIMESTEPS = 4
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("voxcpm2-local")


def get_project_root() -> Path:
    return Path(__file__).resolve().parent


PROJECT_ROOT = get_project_root()
STATIC_DIR = PROJECT_ROOT / "static"
INDEX_FILE = STATIC_DIR / "index.html"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REFERENCES_DIR = PROJECT_ROOT / "references"
TEMP_DIR = PROJECT_ROOT / "temp"

_model: Any = None
_model_lock = threading.Lock()
_generation_lock = threading.Lock()

app = FastAPI(title=APP_TITLE)


def ensure_dirs() -> None:
    for directory in (STATIC_DIR, OUTPUTS_DIR, REFERENCES_DIR, TEMP_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def check_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "message": message},
    )


def safe_int_timesteps(value: Any) -> int:
    if value is None or str(value).strip() == "":
        return DEFAULT_TIMESTEPS
    try:
        timesteps = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("inference_timesteps 参数非法，只能是 4、6、8、10。") from exc

    if timesteps not in ALLOWED_TIMESTEPS:
        raise ValueError("inference_timesteps 参数非法，只能是 4、6、8、10。")
    return timesteps


def preview_text(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def get_model() -> Any:
    global _model
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        try:
            logger.info("模型开始加载: %s, device=%s", MODEL_ID, DEVICE)
            from voxcpm import VoxCPM

            _model = VoxCPM.from_pretrained(
                MODEL_ID,
                device="cpu",
                optimize=False,
                load_denoiser=False,
            )
            logger.info("模型加载完成")
            return _model
        except Exception as exc:  # noqa: BLE001
            logger.exception("模型加载失败")
            raise RuntimeError(f"模型加载失败：{exc}") from exc


def get_sample_rate(model: Any, generated: Any = None) -> int:
    if isinstance(generated, tuple) and len(generated) >= 2:
        maybe_rate = generated[1]
        if isinstance(maybe_rate, (int, float)):
            return int(maybe_rate)

    tts_model = getattr(model, "tts_model", None)
    sample_rate = getattr(tts_model, "sample_rate", None)
    if sample_rate is None:
        sample_rate = getattr(model, "sample_rate", None)
    return int(sample_rate or 16000)


def get_audio_array(generated: Any) -> np.ndarray:
    audio = generated
    if isinstance(generated, tuple) and generated:
        audio = generated[0]
    elif isinstance(generated, dict):
        for key in ("wav", "audio", "speech", "samples"):
            if key in generated:
                audio = generated[key]
                break

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()

    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 2 and 1 in array.shape:
        array = np.squeeze(array)
    return array


def make_output_filename(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"{prefix}_{timestamp}_{suffix}.wav"


def write_output_wav(generated: Any, model: Any, prefix: str) -> Path:
    output_name = make_output_filename(prefix)
    output_path = OUTPUTS_DIR / output_name
    sample_rate = get_sample_rate(model, generated)
    audio = get_audio_array(generated)
    sf.write(str(output_path), audio, sample_rate)
    return output_path


def guard_output_filename(filename: str) -> Path:
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="输出文件名非法。")
    if Path(filename).name != filename or not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="输出文件名非法。")

    output_path = (OUTPUTS_DIR / filename).resolve()
    outputs_root = OUTPUTS_DIR.resolve()
    if outputs_root != output_path.parent:
        raise HTTPException(status_code=400, detail="路径穿越访问已被拒绝。")
    if not output_path.exists() or not output_path.is_file():
        raise HTTPException(status_code=404, detail="输出文件不存在。")
    return output_path


async def save_upload_file(upload_file: UploadFile) -> Path:
    original_name = upload_file.filename or ""
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        raise ValueError("文件格式不支持，请上传 wav、mp3、m4a、aac 或 flac。")

    temp_name = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{extension}"
    temp_path = TEMP_DIR / temp_name
    total_bytes = 0

    try:
        with temp_path.open("wb") as file_obj:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise ValueError("文件超过 50MB，请换用更短的参考音频。")
                file_obj.write(chunk)
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload_file.close()

    if total_bytes == 0:
        temp_path.unlink(missing_ok=True)
        raise ValueError("上传文件为空。")

    return temp_path


def convert_to_reference_wav(input_path: Path) -> Path:
    ffmpeg_path = check_ffmpeg()
    if not ffmpeg_path:
        raise RuntimeError("未检测到 ffmpeg，请先安装 ffmpeg 并确认 ffmpeg -version 可执行。")

    output_name = f"reference_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.wav"
    output_path = REFERENCES_DIR / output_name
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_path),
    ]

    logger.info("ffmpeg 转换开始: %s -> %s", input_path.name, output_path.name)
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        logger.error("ffmpeg 转换失败: %s", stderr[:500])
        raise RuntimeError(f"ffmpeg 转换失败：{stderr[:300] or '未知错误'}")

    logger.info("ffmpeg 转换完成: %s", output_path.name)
    return output_path


def build_controlled_text(text: str, control: str) -> str:
    text = text.strip()
    control = control.strip()
    if control:
        return f"({control}){text}"
    return text


def acquire_generation_lock() -> bool:
    return _generation_lock.acquire(blocking=False)


def release_generation_lock() -> None:
    if _generation_lock.locked():
        _generation_lock.release()


def generate_tts(text: str, control: str, inference_timesteps: int) -> Path:
    final_text = build_controlled_text(text, control)
    logger.info("当前生成模式: tts")
    logger.info("生成开始: timesteps=%s, text=%s", inference_timesteps, preview_text(final_text))
    model = get_model()
    generated = model.generate(
        text=final_text,
        cfg_value=CFG_VALUE,
        inference_timesteps=inference_timesteps,
    )
    output_path = write_output_wav(generated, model, "tts")
    logger.info("生成成功: %s", output_path.name)
    return output_path


def generate_clone(
    text: str,
    control: str,
    reference_wav: Path,
    inference_timesteps: int,
) -> Path:
    final_text = build_controlled_text(text, control)
    logger.info("当前生成模式: clone")
    logger.info("生成开始: timesteps=%s, text=%s", inference_timesteps, preview_text(final_text))
    model = get_model()
    generated = model.generate(
        text=final_text,
        reference_wav_path=str(reference_wav),
        cfg_value=CFG_VALUE,
        inference_timesteps=inference_timesteps,
    )
    output_path = write_output_wav(generated, model, "clone")
    logger.info("生成成功: %s", output_path.name)
    return output_path


def generate_ultimate_clone(
    text: str,
    prompt_text: str,
    reference_wav: Path,
    inference_timesteps: int,
) -> Path:
    logger.info("当前生成模式: ultimate")
    logger.info("生成开始: timesteps=%s, text=%s", inference_timesteps, preview_text(text))
    model = get_model()
    generated = model.generate(
        text=text,
        prompt_wav_path=str(reference_wav),
        prompt_text=prompt_text,
        reference_wav_path=str(reference_wav),
        cfg_value=CFG_VALUE,
        inference_timesteps=inference_timesteps,
    )
    output_path = write_output_wav(generated, model, "ultimate")
    logger.info("生成成功: %s", output_path.name)
    return output_path


ensure_dirs()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def startup_event() -> None:
    ensure_dirs()
    logger.info("服务启动")
    logger.info("项目根目录: %s", PROJECT_ROOT)
    logger.info("outputs 路径: %s", OUTPUTS_DIR)
    logger.info("references 路径: %s", REFERENCES_DIR)
    logger.info("temp 路径: %s", TEMP_DIR)
    if check_ffmpeg():
        logger.info("ffmpeg 已检测到")
    else:
        logger.warning("未检测到 ffmpeg，克隆模式会在请求时返回明确错误")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.warning("请求参数格式错误: %s", exc)
    return json_error("请求参数格式错误，请检查表单参数。", status_code=422)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return json_error(str(exc.detail), status_code=exc.status_code)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("未处理异常")
    return json_error(f"服务内部错误：{exc}", status_code=500)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(INDEX_FILE))


@app.get("/health")
async def health() -> dict:
    return {
        "success": True,
        "status": "ok",
        "device": DEVICE,
        "model_loaded": _model is not None,
        "busy": _generation_lock.locked(),
    }


@app.get("/api/status")
async def status() -> dict:
    return {
        "success": True,
        "device": DEVICE,
        "model_loaded": _model is not None,
        "busy": _generation_lock.locked(),
        "outputs_dir": str(OUTPUTS_DIR),
        "references_dir": str(REFERENCES_DIR),
        "temp_dir": str(TEMP_DIR),
    }


@app.post("/api/tts")
async def api_tts(
    text: str = Form(""),
    control: str = Form(""),
    inference_timesteps: str = Form(str(DEFAULT_TIMESTEPS)),
) -> JSONResponse:
    text = text.strip()
    control = control.strip()
    if not text:
        return json_error("文本不能为空。")
    try:
        timesteps = safe_int_timesteps(inference_timesteps)
    except ValueError as exc:
        return json_error(str(exc))

    if not acquire_generation_lock():
        return json_error("当前已有任务正在生成，请等待完成。", status_code=429)

    try:
        output_path = generate_tts(text, control, timesteps)
        return JSONResponse(
            {
                "success": True,
                "filename": output_path.name,
                "url": f"/outputs/{output_path.name}",
            }
        )
    except ValueError as exc:
        logger.warning("请求参数错误: %s", exc)
        return json_error(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("生成失败")
        return json_error(f"生成失败：{exc}", status_code=500)
    finally:
        release_generation_lock()


@app.post("/api/clone")
async def api_clone(
    text: str = Form(""),
    control: str = Form(""),
    reference_audio: Optional[UploadFile] = File(None),
    inference_timesteps: str = Form(str(DEFAULT_TIMESTEPS)),
) -> JSONResponse:
    text = text.strip()
    control = control.strip()
    if not text:
        return json_error("文本不能为空。")
    if reference_audio is None:
        return json_error("声音克隆必须上传参考音频。")
    try:
        timesteps = safe_int_timesteps(inference_timesteps)
    except ValueError as exc:
        return json_error(str(exc))

    if not acquire_generation_lock():
        return json_error("当前已有任务正在生成，请等待完成。", status_code=429)

    try:
        temp_audio = await save_upload_file(reference_audio)
        reference_wav = convert_to_reference_wav(temp_audio)
        output_path = generate_clone(text, control, reference_wav, timesteps)
        return JSONResponse(
            {
                "success": True,
                "filename": output_path.name,
                "url": f"/outputs/{output_path.name}",
                "reference": reference_wav.name,
            }
        )
    except ValueError as exc:
        logger.warning("请求参数错误: %s", exc)
        return json_error(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("生成失败")
        return json_error(f"生成失败：{exc}", status_code=500)
    finally:
        release_generation_lock()


@app.post("/api/ultimate-clone")
async def api_ultimate_clone(
    text: str = Form(""),
    prompt_text: str = Form(""),
    reference_audio: Optional[UploadFile] = File(None),
    inference_timesteps: str = Form(str(DEFAULT_TIMESTEPS)),
) -> JSONResponse:
    text = text.strip()
    prompt_text = prompt_text.strip()
    if not text:
        return json_error("文本不能为空。")
    if reference_audio is None:
        return json_error("高保真克隆必须上传参考音频。")
    if not prompt_text:
        return json_error("高保真克隆必须填写参考音频逐字稿。")
    try:
        timesteps = safe_int_timesteps(inference_timesteps)
    except ValueError as exc:
        return json_error(str(exc))

    if not acquire_generation_lock():
        return json_error("当前已有任务正在生成，请等待完成。", status_code=429)

    try:
        temp_audio = await save_upload_file(reference_audio)
        reference_wav = convert_to_reference_wav(temp_audio)
        output_path = generate_ultimate_clone(text, prompt_text, reference_wav, timesteps)
        return JSONResponse(
            {
                "success": True,
                "filename": output_path.name,
                "url": f"/outputs/{output_path.name}",
                "reference": reference_wav.name,
            }
        )
    except ValueError as exc:
        logger.warning("请求参数错误: %s", exc)
        return json_error(str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.exception("生成失败")
        return json_error(f"生成失败：{exc}", status_code=500)
    finally:
        release_generation_lock()


@app.get("/outputs/{filename}")
async def get_output(filename: str) -> FileResponse:
    output_path = guard_output_filename(filename)
    return FileResponse(
        str(output_path),
        media_type="audio/wav",
        filename=filename,
    )
