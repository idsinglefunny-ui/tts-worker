"""
IndexTTS2 多源 Worker
支持从多个后端并行获取任务，模型懒加载，空闲时自动卸载

使用方法：
    uv run worker_multi.py --config worker_multi.yaml

特性：
1. 多源获取：支持从多个 backend-url 并行获取任务
2. 懒加载：有任务时才加载模型
3. 自动卸载：30分钟无任务自动卸载模型释放显存
4. 异步上传：合成完成后异步上传结果，不阻塞主循环获取下一个任务
"""
import os
import sys
import argparse
import time
import logging
import tempfile
import signal
import threading
import queue
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass

# 设置路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, "indextts"))

# 禁用代理
if os.getenv("INDEXTTS_NO_PROXY", "1") == "1":
    for proxy_var in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"]:
        os.environ.pop(proxy_var, None)
    no_proxy_hosts = "huggingface.co,cdn-lfs.huggingface.co"
    existing_no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy")
    if existing_no_proxy:
        no_proxy_hosts = existing_no_proxy + "," + no_proxy_hosts
    os.environ["NO_PROXY"] = no_proxy_hosts
    os.environ["no_proxy"] = no_proxy_hosts

# 修复 Windows 下 kaldifst/wetext 的 DLL 加载问题
# 在导入任何可能触发 kaldifst 加载的模块之前设置 DLL 搜索路径
if sys.platform == 'win32' and hasattr(os, 'add_dll_directory'):
    try:
        import site
        site_packages = site.getsitepackages()
        for pkg_dir in site_packages:
            if os.path.exists(pkg_dir):
                try:
                    os.add_dll_directory(pkg_dir)
                except Exception:
                    pass
    except Exception:
        pass

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import requests

# 预初始化 matplotlib，防止多线程/多进程 import 时内部状态损坏
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot  # noqa: F401 — 触发完整初始化
matplotlib.pyplot.close('all')

# 尝试导入音频处理库
try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False

try:
    import wave
    HAS_WAVE = True
except ImportError:
    HAS_WAVE = False

# 配置日志
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(log_dir, exist_ok=True)
log_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger("TTSWorkerMulti")
logger.setLevel(logging.INFO)


class StatusAwareStreamHandler(logging.StreamHandler):
    """在输出日志前清除状态行，避免重叠"""
    def emit(self, record):
        try:
            self.stream.write('\r' + ' ' * 120 + '\r')
            self.flush()
        except Exception:
            pass
        super().emit(record)


# 控制台输出
console_handler = StatusAwareStreamHandler()
console_handler.setFormatter(log_format)
logger.addHandler(console_handler)

# 按日期滚动写入文件，保留30天
from logging.handlers import TimedRotatingFileHandler
file_handler = TimedRotatingFileHandler(
    os.path.join(log_dir, "worker_multi.log"),
    when="midnight",
    interval=1,
    backupCount=30,
    encoding="utf-8",
)
file_handler.setFormatter(log_format)
logger.addHandler(file_handler)

# 全局变量
running = True
indextts_model = None
model_lock = threading.Lock()
last_task_time = None  # 上次完成任务的时间
IDLE_TIMEOUT_MINUTES = 30  # 空闲超时时间（分钟）

# 状态追踪（供计分牌显示）
status_info = {
    'poll_count': 0,
    'task_completed': 0,
    'task_failed': 0,
    'model_loaded': False,
    'current_state': '启动中',
    'start_time': time.time(),
}
status_lock = threading.Lock()

# 模型加载连续失败计数
MAX_MODEL_LOAD_FAILURES = 3  # 连续失败超过此数停止拉取任务
MODEL_LOAD_BACKOFF = 300  # 连续失败后退避时间（秒）

# 异步上传配置
upload_queue = queue.Queue()
upload_threads: List[threading.Thread] = []
MAX_UPLOAD_WORKERS = 3  # 最大上传线程数
MAX_UPLOAD_RETRY = 3  # 上传最大重试次数
UPLOAD_RETRY_DELAY = 5  # 上传重试间隔（秒）

# 临时文件目录（使用项目目录下的 temp 文件夹）
TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
os.makedirs(TEMP_DIR, exist_ok=True)


def status_reporter():
    """后台线程：每5秒在同一行刷新状态计分牌"""
    global running
    while running:
        with status_lock:
            info = dict(status_info)

        uptime = int(time.time() - info['start_time'])
        hours, remainder = divmod(uptime, 3600)
        minutes, seconds = divmod(remainder, 60)
        uptime_str = f"{hours}h{minutes:02d}m" if hours > 0 else f"{minutes}m{seconds:02d}s"
        model_status = "已加载" if info['model_loaded'] else "未加载"

        line = (
            f"\r[Worker] "
            f"状态: {info['current_state']} | "
            f"轮询: {info['poll_count']} | "
            f"模型: {model_status} | "
            f"完成: {info['task_completed']} | "
            f"失败: {info['task_failed']} | "
            f"运行: {uptime_str}   "
        )
        sys.stderr.write(line)
        sys.stderr.flush()

        for _ in range(50):
            if not running:
                break
            time.sleep(0.1)

    sys.stderr.write('\r' + ' ' * 120 + '\r\n')
    sys.stderr.flush()


@dataclass
class SourceConfig:
    """任务源配置"""
    url: str
    api_key: str
    name: str = ""  # 用于日志标识

    def __post_init__(self):
        if not self.name:
            try:
                from urllib.parse import urlparse
                parsed = urlparse(self.url)
                self.name = parsed.netloc
            except:
                self.name = self.url


def signal_handler(signum, frame):
    """处理终止信号"""
    global running
    logger.info("收到终止信号，正在优雅退出...")
    running = False


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _do_load_model(model_config: Dict[str, Any]) -> bool:
    """实际的模型加载逻辑（内部函数，供线程调用）"""
    global indextts_model

    hf_offline = model_config.get('hf_offline', True)
    if hf_offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        logger.info("已启用 HuggingFace 离线模式，优先使用本地缓存")

    # 修复 Windows 下 kaldifst 的 DLL 加载问题（在导入 IndexTTS2 之前执行）
    import sys
    if sys.platform == 'win32' and hasattr(os, 'add_dll_directory'):
        try:
            import site
            for pkg_dir in site.getsitepackages():
                if os.path.exists(pkg_dir):
                    try:
                        os.add_dll_directory(pkg_dir)
                    except Exception:
                        pass
        except Exception:
            pass

    from indextts.infer_v2 import IndexTTS2

    model_dir = model_config.get('model_dir', 'checkpoints')
    cfg_path = model_config.get('cfg_path', os.path.join(model_dir, "config.yaml"))
    use_fp16 = model_config.get('use_fp16', False)
    use_deepspeed = model_config.get('use_deepspeed', False)
    use_cuda_kernel = model_config.get('use_cuda_kernel', False)

    logger.info(f"正在加载 IndexTTS2 模型，模型目录: {model_dir}")
    logger.info(f"优化选项: FP16={use_fp16}, DeepSpeed={use_deepspeed}, CUDA Kernel={use_cuda_kernel}")

    indextts_model = IndexTTS2(
        model_dir=model_dir,
        cfg_path=cfg_path,
        use_fp16=use_fp16,
        use_deepspeed=use_deepspeed,
        use_cuda_kernel=use_cuda_kernel,
    )
    logger.info("IndexTTS2 模型加载成功")
    return True


def load_model(model_config: Dict[str, Any], timeout: int = 600) -> bool:
    """加载 IndexTTS2 模型（线程安全，带超时保护）"""
    global indextts_model

    with model_lock:
        if indextts_model is not None:
            logger.info("模型已加载，跳过")
            return True

        load_result = [False]
        load_exc = [None]

        def _load_in_thread():
            try:
                load_result[0] = _do_load_model(model_config)
            except Exception as e:
                load_exc[0] = e

        t = threading.Thread(target=_load_in_thread, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if t.is_alive():
            logger.error(f"模型加载超时（{timeout}s），可能卡在下载或GPU初始化")
            return False

        if load_exc[0] is not None:
            import traceback
            tb_str = traceback.format_exception(type(load_exc[0]), load_exc[0], load_exc[0].__traceback__)
            logger.error(f"加载 IndexTTS2 模型失败: {load_exc[0]}\n{''.join(tb_str)}")
            return False

        return load_result[0]


def unload_model():
    """卸载模型，释放 GPU 内存和系统内存"""
    global indextts_model

    with model_lock:
        if indextts_model is None:
            logger.info("模型未加载，跳过卸载")
            return

        logger.info("正在卸载模型...")

        # 1. 清理模型内部的子模块引用
        try:
            # 遍历所有属性，删除大型对象
            attrs_to_delete = []
            for attr_name in dir(indextts_model):
                if not attr_name.startswith('_'):
                    try:
                        attr = getattr(indextts_model, attr_name)
                        # 检查是否是大型对象（模块、张量等）
                        if hasattr(attr, 'parameters') or hasattr(attr, 'state_dict'):
                            attrs_to_delete.append(attr_name)
                    except:
                        pass

            for attr_name in attrs_to_delete:
                try:
                    delattr(indextts_model, attr_name)
                    logger.debug(f"已删除属性: {attr_name}")
                except:
                    pass
        except Exception as e:
            logger.warning(f"清理模型子模块时出错: {e}")

        # 2. 删除模型主引用
        del indextts_model
        indextts_model = None

        # 3. 清理 PyTorch CUDA 缓存
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                if hasattr(torch.cuda, 'reset_peak_memory_stats'):
                    torch.cuda.reset_peak_memory_stats()
                if hasattr(torch.cuda, 'reset_accumulated_memory_stats'):
                    torch.cuda.reset_accumulated_memory_stats()
                logger.info("CUDA 缓存已清空")
        except ImportError:
            pass

        # 4. 清理 transformers 缓存
        try:
            import transformers
            if hasattr(transformers, 'utils') and hasattr(transformers.utils, '_reset_globals'):
                transformers.utils._reset_globals()
        except:
            pass

        # 5. 清理 HuggingFace Hub 缓存
        try:
            import huggingface_hub
            if hasattr(huggingface_hub, 'file_download'):
                huggingface_hub.file_download._CACHED_HF_ENDPOINTS.clear()
        except:
            pass

        # 6. 多次垃圾回收（强制回收所有代）
        import gc
        for _ in range(3):
            gc.collect(0)
            gc.collect(1)
            gc.collect(2)

        # 7. Windows 下强制释放内存
        try:
            import sys
            import ctypes

            if sys.platform == 'win32':
                kernel32 = ctypes.windll.kernel32
                psapi = ctypes.windll.psapi

                # 获取当前进程句柄
                GetCurrentProcess = kernel32.GetCurrentProcess
                GetCurrentProcess.restype = ctypes.c_void_p
                handle = GetCurrentProcess()

                # 方法1: SetProcessWorkingSetSize - 设置最小和最大工作集大小为 -1
                # 这会强制操作系统回收尽可能多的内存页
                SetProcessWorkingSetSize = kernel32.SetProcessWorkingSetSize
                SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
                SetProcessWorkingSetSize.restype = ctypes.c_bool

                # (-1, -1) 表示尽可能减少工作集
                result = SetProcessWorkingSetSize(handle, -1, -1)
                if result:
                    logger.info("已调用 SetProcessWorkingSetSize 释放系统内存")
                else:
                    # 方法2: EmptyWorkingSets
                    try:
                        psapi.EmptyWorkingSets(handle)
                        logger.info("已调用 EmptyWorkingSets 释放系统内存")
                    except:
                        pass

        except Exception as e:
            logger.debug(f"Windows 内存释放失败: {e}")

        # 8. 最终垃圾回收
        gc.collect()

        logger.info("模型已卸载，GPU 内存和系统内存已释放")


def download_audio(url: str) -> str:
    """下载音频文件到本地临时目录"""
    logger.info(f"下载音频: {url}")
    response = requests.get(url, timeout=60, stream=True)
    response.raise_for_status()

    content_type = response.headers.get('Content-Type', '')
    if 'wav' in content_type or url.endswith('.wav'):
        suffix = '.wav'
    elif 'mp3' in content_type or url.endswith('.mp3'):
        suffix = '.mp3'
    else:
        suffix = '.wav'

    # 使用本地 temp 目录
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=TEMP_DIR)
    for chunk in response.iter_content(chunk_size=8192):
        temp_file.write(chunk)
    temp_file.close()

    logger.info(f"音频已下载到: {temp_file.name}")
    return temp_file.name


def get_audio_duration(audio_path: str) -> Optional[float]:
    """获取音频时长（秒）"""
    if HAS_SOUNDFILE:
        try:
            info = sf.info(audio_path)
            return float(info.duration)
        except Exception as e:
            logger.warning(f"使用 soundfile 获取音频时长失败: {e}")

    if HAS_WAVE:
        try:
            import wave
            with wave.open(audio_path, 'r') as wav_file:
                frames = wav_file.getnframes()
                sample_rate = wav_file.getframerate()
                return frames / float(sample_rate)
        except Exception as e:
            logger.warning(f"使用 wave 获取音频时长失败: {e}")

    return None


def synthesize(task: Dict[str, Any], timeout: int = 900) -> Tuple[bool, str, float, float, str]:
    """
    执行 TTS 合成（带超时保护）

    Args:
        timeout: 合成超时时间（秒），默认 900 秒（15 分钟）
              长文本（100+ 秒音频）可能需要 5-10 分钟处理时间

    Returns:
        (成功, 音频文件路径, 音频时长, 纯合成耗时, 错误信息)
    """
    global indextts_model

    if indextts_model is None:
        return False, "", 0, 0, "模型未加载"

    result = [False, "", 0.0, 0.0, ""]

    def _do_synthesize():
        text = task.get("text", "")
        voice_url = task.get("voiceURL", "")
        emotion_params = task.get("emotionParams", {})

        if not text:
            result[:] = [False, "", 1, 0, "文本为空"]
            return

        if not voice_url:
            result[:] = [False, "", 1, 0, "参考音频 URL 为空"]
            return

        temp_files = []

        try:
            voice_file = download_audio(voice_url)
            temp_files.append(voice_file)

            infer_kwargs = {
                'verbose': False,
                'max_text_tokens_per_segment': 120,
            }

            if emotion_params:
                method = emotion_params.get("method", 0)
                weight = emotion_params.get("weight", 1.0)
                use_random = emotion_params.get("useRandom", False)

                if method == 1 and emotion_params.get("refAudioURL"):
                    emo_ref_file = download_audio(emotion_params["refAudioURL"])
                    temp_files.append(emo_ref_file)
                    infer_kwargs['emo_audio_prompt'] = emo_ref_file
                    infer_kwargs['emo_alpha'] = weight
                elif method == 2 and emotion_params.get("vector"):
                    emo_vector = emotion_params["vector"]
                    if isinstance(emo_vector, list) and len(emo_vector) == 8:
                        emo_vector = indextts_model.normalize_emo_vec(emo_vector, apply_bias=True)
                        infer_kwargs['emo_vector'] = emo_vector
                        infer_kwargs['use_random'] = use_random
                        infer_kwargs['emo_alpha'] = weight
                elif method == 3 and emotion_params.get("text"):
                    infer_kwargs['use_emo_text'] = True
                    infer_kwargs['emo_text'] = emotion_params["text"]
                    infer_kwargs['emo_alpha'] = weight
                    infer_kwargs['use_random'] = use_random
                else:
                    if weight != 1.0:
                        infer_kwargs['emo_alpha'] = weight

            # 使用本地 temp 目录
            output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav', dir=TEMP_DIR)
            output_path = output_file.name
            output_file.close()
            temp_files.append(output_path)

            logger.info(f"开始合成: {text[:50]}...")
            infer_start_time = time.time()
            indextts_model.infer(
                spk_audio_prompt=voice_file,
                text=text,
                output_path=output_path,
                **infer_kwargs
            )
            infer_time = time.time() - infer_start_time
            logger.info(f"纯合成耗时: {infer_time:.3f}s")

            if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                result[:] = [False, "", 1, 0, "合成失败：输出文件为空"]
                return

            duration = get_audio_duration(output_path) or 0
            logger.info(f"合成成功，音频时长: {duration:.2f}s, 纯合成耗时: {infer_time:.3f}s")
            temp_files.remove(output_path)
            result[:] = [True, output_path, duration, infer_time, ""]

        except Exception as e:
            logger.error(f"合成失败: {e}", exc_info=True)
            result[:] = [False, "", 1, 0, str(e)]
        finally:
            for f in temp_files:
                try:
                    if os.path.exists(f):
                        os.unlink(f)
                except Exception as e:
                    logger.warning(f"清理临时文件失败: {f}, {e}")

    t = threading.Thread(target=_do_synthesize, daemon=True)
    t.start()
    t.join(timeout=timeout)

    if t.is_alive():
        logger.error(f"合成超时（{timeout}s），可能卡在GPU推理")
        return False, "", 0, 0, f"合成超时（{timeout}s）"

    return result[0], result[1], result[2], result[3], result[4]


class SourceWorker:
    """单个源的工作客户端"""

    def __init__(self, source: SourceConfig, provider: str = "indextts2"):
        self.source = source
        self.provider = provider
        self.session = requests.Session()
        self.session.headers.update({
            "X-Worker-API-Key": source.api_key,
        })

    def fetch_task(self) -> Optional[Dict[str, Any]]:
        """获取一个任务"""
        try:
            url = f"{self.source.url.rstrip('/')}/tts/worker/fetch"
            params = {"provider": self.provider}
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()

            result = response.json()
            if result.get("code") == 0:
                data = result.get("data")
                if data:
                    data['_source'] = self.source
                    logger.info(f"[{self.source.name}] 获取到任务: {data.get('taskID')}")
                    return data
                else:
                    return None
            else:
                logger.warning(f"[{self.source.name}] 获取任务失败: {result.get('msg')}")
                return None
        except requests.exceptions.RequestException as e:
            logger.error(f"[{self.source.name}] 获取任务请求失败: {e}")
            return None
        except Exception as e:
            logger.error(f"[{self.source.name}] 获取任务异常: {e}")
            return None

    def report_start(self, task_id: str, version: int) -> bool:
        """上报任务开始处理"""
        try:
            url = f"{self.source.url.rstrip('/')}/tts/worker/start"
            data = {"taskID": task_id, "version": version}
            response = self.session.post(url, json=data, timeout=30)
            response.raise_for_status()

            result = response.json()
            if result.get("code") == 0:
                logger.info(f"[{self.source.name}] 任务 {task_id} 已标记为处理中")
                return True
            else:
                logger.warning(f"[{self.source.name}] 上报开始失败: {result.get('msg')}")
                return False
        except Exception as e:
            logger.error(f"[{self.source.name}] 上报开始失败: {e}")
            return False

    def heartbeat(self) -> bool:
        """发送心跳"""
        try:
            url = f"{self.source.url.rstrip('/')}/tts/worker/heartbeat"
            response = self.session.post(url, json={}, timeout=10)
            response.raise_for_status()
            return True
        except Exception as e:
            logger.warning(f"[{self.source.name}] 心跳发送失败: {e}")
            return False

    def submit_result_async(self, task_id: str, version: int, success: bool,
                          audio_path: str = "", audio_duration: float = 0,
                          infer_time: float = 0, error: str = "") -> None:
        """将任务结果添加到上传队列（异步上传，不阻塞主循环）"""
        upload_queue.put({
            'worker': self,
            'task_id': task_id,
            'version': version,
            'success': success,
            'audio_path': audio_path,
            'audio_duration': audio_duration,
            'infer_time': infer_time,
            'error': error,
            'timestamp': time.time()
        })
        logger.info(f"[{self.source.name}] 任务 {task_id} 已加入上传队列")
        return None

    def do_submit(self, task: Dict[str, Any]) -> bool:
        """执行实际的上传操作（带重试）"""
        task_id = task['task_id']
        version = task['version']
        success = task['success']
        audio_path = task['audio_path']
        audio_duration = task['audio_duration']
        infer_time = task['infer_time']
        error = task['error']

        last_error = ""

        for attempt in range(1, MAX_UPLOAD_RETRY + 1):
            try:
                url = f"{self.source.url.rstrip('/')}/tts/worker/complete"

                data = {
                    "taskID": task_id,
                    "version": str(version),
                    "success": "true" if success else "false",
                }

                files = {}

                if success and audio_path and os.path.exists(audio_path):
                    data["audioDuration"] = str(audio_duration)
                    data["inferTime"] = str(infer_time)
                    files["audio"] = ("audio.wav", open(audio_path, "rb"), "audio/wav")
                else:
                    data["error"] = error

                response = self.session.post(url, data=data, files=files, timeout=120)

                if "audio" in files:
                    files["audio"][1].close()

                response.raise_for_status()

                result = response.json()
                if result.get("code") == 0:
                    logger.info(f"[{self.source.name}] 任务 {task_id} 结果已提交")
                    self._cleanup_audio(audio_path)
                    return True
                else:
                    last_error = result.get('msg', '未知错误')
                    logger.warning(f"[{self.source.name}] 提交结果失败 (尝试 {attempt}/{MAX_UPLOAD_RETRY}): {last_error}")

            except Exception as e:
                last_error = str(e)
                logger.error(f"[{self.source.name}] 提交结果失败 (尝试 {attempt}/{MAX_UPLOAD_RETRY}): {e}")

            if attempt < MAX_UPLOAD_RETRY:
                logger.info(f"[{self.source.name}] {UPLOAD_RETRY_DELAY}秒后重试...")
                time.sleep(UPLOAD_RETRY_DELAY)

        logger.error(f"[{self.source.name}] 任务 {task_id} 提交结果失败，已重试 {MAX_UPLOAD_RETRY} 次: {last_error}")
        self._cleanup_audio(audio_path)
        return False

    def _cleanup_audio(self, audio_path: str):
        """清理音频文件"""
        if audio_path and os.path.exists(audio_path):
            try:
                os.unlink(audio_path)
            except Exception as e:
                logger.warning(f"清理音频文件失败: {e}")


def upload_worker():
    """上传工作线程"""
    global running
    logger.info("上传工作线程已启动")

    while running:
        try:
            task = upload_queue.get(timeout=5)
            if task is None:
                continue

            worker = task['worker']
            worker.do_submit(task)

        except Exception:
            pass

    logger.info("上传工作线程已退出")


def start_upload_workers(num_workers: int = MAX_UPLOAD_WORKERS):
    """启动上传工作线程"""
    global upload_threads

    for i in range(num_workers):
        t = threading.Thread(
            target=upload_worker,
            name=f"UploadWorker-{i}",
            daemon=True
        )
        upload_threads.append(t)
        t.start()

    logger.info(f"已启动 {len(upload_threads)} 个上传工作线程")


def fetch_task_parallel(workers: List[SourceWorker]) -> Optional[Tuple[Dict[str, Any], SourceWorker]]:
    """并行从所有源获取任务"""
    executor = ThreadPoolExecutor(max_workers=len(workers))
    futures = {executor.submit(w.fetch_task): w for w in workers}

    found = None
    try:
        for future in as_completed(futures, timeout=35):
            worker = futures[future]
            try:
                task = future.result()
                if task is not None and found is None:
                    found = (task, worker)
            except Exception as e:
                logger.error(f"[{worker.source.name}] 获取任务异常: {e}")
    except TimeoutError:
        logger.warning("部分源获取任务超时")
    finally:
        executor.shutdown(wait=False)

    return found


def run_worker(config: Dict[str, Any]):
    """运行 Worker 主循环"""
    global running, last_task_time

    sources = []
    for s in config.get('sources', []):
        sources.append(SourceConfig(
            url=s['url'],
            api_key=s['api_key'],
            name=s.get('name', '')
        ))

    if not sources:
        logger.error("未配置任何任务源")
        return

    provider = config.get('provider', 'indextts2')
    poll_interval = config.get('poll_interval', 2)
    model_config = config.get('model', {})
    synthesize_timeout = config.get('synthesize_timeout', 900)  # 默认 900 秒

    workers = [SourceWorker(s, provider) for s in sources]

    start_upload_workers()

    # 启动状态计分牌线程
    with status_lock:
        status_info['start_time'] = time.time()
    status_thread = threading.Thread(target=status_reporter, name="StatusReporter", daemon=True)
    status_thread.start()

    logger.info("=" * 60)
    logger.info("IndexTTS2 多源 Worker 已启动")
    logger.info("=" * 60)
    logger.info(f"任务源数量: {len(sources)}")
    for i, s in enumerate(sources, 1):
        logger.info(f"  [{i}] {s.name}: {s.url}")
    logger.info(f"Provider: {provider}")
    logger.info(f"轮询间隔: {poll_interval}s")
    logger.info(f"合成超时: {synthesize_timeout}s")
    logger.info(f"空闲超时: {IDLE_TIMEOUT_MINUTES} 分钟")
    logger.info(f"上传线程数: {MAX_UPLOAD_WORKERS}")
    logger.info("=" * 60)

    for worker in workers:
        worker.heartbeat()

    last_heartbeat = time.time()
    heartbeat_interval = 60
    model_load_failures = 0  # 连续加载失败次数

    while running:
        try:
            if time.time() - last_heartbeat >= heartbeat_interval:
                for worker in workers:
                    worker.heartbeat()
                last_heartbeat = time.time()

            if last_task_time is not None and indextts_model is not None:
                idle_time = time.time() - last_task_time
                if idle_time >= IDLE_TIMEOUT_MINUTES * 60:
                    logger.info(f"空闲时间超过 {IDLE_TIMEOUT_MINUTES} 分钟，卸载模型...")
                    unload_model()
                    with status_lock:
                        status_info['model_loaded'] = False

            # 连续加载失败超过阈值，停止拉取任务，退避等待后重试
            if model_load_failures >= MAX_MODEL_LOAD_FAILURES:
                logger.warning(
                    f"模型连续加载失败 {model_load_failures} 次，"
                    f"退避 {MODEL_LOAD_BACKOFF}s 后重试..."
                )
                with status_lock:
                    status_info['current_state'] = '退避等待'
                time.sleep(MODEL_LOAD_BACKOFF)
                with status_lock:
                    status_info['current_state'] = '加载模型'
                if load_model(model_config):
                    model_load_failures = 0
                    logger.info("退避后模型加载成功，恢复拉取任务")
                    with status_lock:
                        status_info['model_loaded'] = True
                else:
                    logger.error("退避后模型加载仍然失败")
                continue

            with status_lock:
                status_info['current_state'] = '拉取任务'
            result = fetch_task_parallel(workers)

            with status_lock:
                status_info['poll_count'] += 1

            if result is None:
                with status_lock:
                    status_info['current_state'] = '空闲'
                time.sleep(poll_interval)
                continue

            task, worker = result
            task_id = task.get("taskID", "unknown")
            version = task.get("version", 0)

            logger.info(f"[{worker.source.name}] 开始处理任务: {task_id}")

            # 先上报开始处理（无论模型是否加载）
            if not worker.report_start(task_id, version):
                logger.warning(f"[{worker.source.name}] 上报开始失败，跳过任务: {task_id}")
                time.sleep(poll_interval)
                continue

            version += 1  # 上报成功后版本号+1

            # 懒加载模型
            if indextts_model is None:
                with status_lock:
                    status_info['current_state'] = '加载模型'
                logger.info("模型未加载，正在加载...")
                if not load_model(model_config):
                    model_load_failures += 1
                    logger.error(f"模型加载失败（连续第 {model_load_failures} 次）")
                    worker.submit_result_async(task_id, version, False, error="模型加载失败")
                    with status_lock:
                        status_info['task_failed'] += 1
                    time.sleep(poll_interval)
                    continue

            # 模型加载成功，重置失败计数
            model_load_failures = 0
            with status_lock:
                status_info['model_loaded'] = True

            with status_lock:
                status_info['current_state'] = '合成中'
            success, audio_path, duration, infer_time, error = synthesize(task, timeout=synthesize_timeout)

            worker.submit_result_async(
                task_id, version, success, audio_path, duration, infer_time, error
            )

            last_task_time = time.time()

            with status_lock:
                if success:
                    status_info['task_completed'] += 1
                    status_info['current_state'] = '空闲'
                else:
                    status_info['task_failed'] += 1
                    status_info['current_state'] = '空闲'

            if success:
                logger.info(f"[{worker.source.name}] 任务合成完成: {task_id}, 音频时长: {duration:.2f}s, 纯合成耗时: {infer_time:.3f}s")
            else:
                logger.warning(f"[{worker.source.name}] 任务失败: {task_id}, 错误: {error}")

        except KeyboardInterrupt:
            logger.info("收到中断信号，正在退出...")
            break
        except Exception as e:
            logger.error(f"Worker 循环异常: {e}", exc_info=True)
            time.sleep(poll_interval * 2)

    with status_lock:
        status_info['current_state'] = '停止中'

    logger.info("等待上传队列完成...")
    time.sleep(5)

    if indextts_model is not None:
        unload_model()

    logger.info("Worker 已停止")


PID_FILE = os.path.join(tempfile.gettempdir(), "index_tts_worker_multi.pid")


def check_and_write_pid():
    """检查是否有同配置的 worker 进程已在运行，没有则写入 PID 文件"""
    try:
        with open(PID_FILE, 'r') as f:
            old_pid_str = f.read().strip()
            if old_pid_str:
                import psutil
                old_pid = int(old_pid_str)
                if psutil.pid_exists(old_pid):
                    proc = psutil.Process(old_pid)
                    if proc.is_running() and 'worker_multi' in ' '.join(proc.cmdline()):
                        print(f"Worker 已在运行 (PID={old_pid})，退出。如需重启请先终止旧进程。")
                        sys.exit(1)
                # 旧进程已死，清理
    except (FileNotFoundError, ValueError, PermissionError):
        pass
    except ImportError:
        # 没有 psutil，简单检查
        try:
            with open(PID_FILE, 'r') as f:
                old_pid_str = f.read().strip()
            if old_pid_str:
                old_pid = int(old_pid_str)
                # 尝试发信号检查进程是否存在
                os.kill(old_pid, 0)
                print(f"Worker 已在运行 (PID={old_pid})，退出。如需重启请先终止旧进程。")
                sys.exit(1)
        except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
            pass

    with open(PID_FILE, 'w') as f:
        f.write(str(os.getpid()))


def cleanup_pid():
    """退出时清理 PID 文件"""
    try:
        os.unlink(PID_FILE)
    except FileNotFoundError:
        pass


def main():
    parser = argparse.ArgumentParser(description="IndexTTS2 多源 Worker")
    parser.add_argument("--config", type=str, default="worker_multi.yaml",
                        help="配置文件路径")

    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"配置文件不存在: {args.config}")
        sys.exit(1)

    check_and_write_pid()

    config = load_config(args.config)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        run_worker(config)
    finally:
        cleanup_pid()


if __name__ == "__main__":
    main()
