import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / ".runtime" / "dashboard_jobs"
TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def dataset_path(name, root=ROOT):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(name)):
        raise ValueError("数据集名称无效")
    path = root / "data" / name
    if path.resolve().parent != (root / "data").resolve():
        raise ValueError("数据集必须位于项目 data 目录内")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("market") != "binance_usdm" or manifest.get("complete") is not True:
        raise ValueError("请选择已完整下载的 U 本位数据集")
    return path


def command_for(kind, params, output_name, root=ROOT):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", output_name):
        raise ValueError("输出名称无效")
    command = [str(root / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else sys.executable, "-u", "-B", "-m"]
    if kind in ("orderflow_data", "futures_data", "orderflow_train"):
        start, end = (date.fromisoformat(str(params[key])) for key in ("start", "end"))
        if start >= end or end > datetime.now(timezone.utc).date():
            raise ValueError("开始日期必须早于结束日期，结束日期不能晚于今天 UTC")
    if kind == "orderflow_data":
        return command + ["data_pipeline.orderflow", "--start", str(start), "--end", str(end), "--database", str(root / "data" / "orderflow.duckdb")], None
    if kind == "futures_data":
        target = root / "data" / output_name
        return command + ["data_pipeline.futures", "--start", str(start), "--end", str(end), "--data-dir", str(target)], target
    if kind not in ("orderflow_train", "futures_train"):
        raise ValueError("未知任务类型")
    source = dataset_path(params["dataset"], root)
    target = root / "research" / output_name
    if target.exists():
        raise ValueError("实验已存在，请使用新的名称")
    hold = int(params["hold"])
    if hold not in (1, 3, 6):
        raise ValueError("决策周期应为 4、12 或 24 小时")
    if kind == "futures_train":
        generations, population = int(params["generations"]), int(params["population"])
        if not 16 <= generations <= 2048 or population not in (64, 128, 256, 512):
            raise ValueError("训练预算超出允许范围")
        return command + ["model_core.futures", "--data-dir", str(source), "--output-dir", str(target), "--objective", "sharpe", "--generations", str(generations), "--population", str(population), "--weight-decay", "0.02", "--hold", str(hold)], target
    validation, test = (date.fromisoformat(str(params[key])) for key in ("validation_start", "test_start"))
    if not start < validation < test < end or min((validation-start).days, (test-validation).days, (end-test).days) < 3:
        raise ValueError("按训练 → 验证 → 探索排列日期，每段至少 3 天")
    epochs, window = int(params["epochs"]), int(params["window"])
    seeds = [int(value) for value in params["seeds"]]
    if not 1 <= epochs <= 2000 or window not in (15, 30, 60, 120, 240) or not 1 <= len(seeds) <= 5 or len(set(seeds)) != len(seeds) or any(not 0 <= value < 2147483648 for value in seeds):
        raise ValueError("轮数、窗口或随机种子无效")
    import duckdb

    with duckdb.connect(str(root / "data" / "orderflow.duckdb"), read_only=True) as con:
        for symbol in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
            count = con.execute("SELECT count(*) FROM imports WHERE symbol=? AND day>=? AND day<?", [symbol, start, end]).fetchone()[0]
            if count != (end-start).days:
                raise ValueError(f"{symbol} 的订单流日期不完整，请先更新数据")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    ms = lambda value: int(datetime.combine(value, datetime.min.time(), timezone.utc).timestamp() * 1000)
    if ms(start) < manifest["start_ms"] + 32 * 86400000 or ms(end) > manifest["end_ms"] - 14400000:
        raise ValueError("合约快照需覆盖训练范围，并留出至少 32 天特征预热和末尾 4 小时；请先更新合约快照")
    return command + ["model_core.orderflow", "--database", str(root / "data" / "orderflow.duckdb"), "--data-dir", str(source), "--output-dir", str(target), "--start", str(start), "--validation-start", str(validation), "--test-start", str(test), "--end", str(end), "--epochs", str(epochs), "--window", str(window), "--hold", str(hold), "--seeds", *map(str, seeds)], target


def alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def active_job(jobs=JOBS):
    lock = jobs / "active.lock"
    if not lock.exists():
        return None
    try:
        job_id = lock.read_text().strip()
        path = jobs / job_id / "job.json"
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        if time.time() - lock.stat().st_mtime > 30:
            lock.unlink(missing_ok=True)
            return None
        return {"status": "starting", "id": "pending", "title": "任务正在建立，请稍候"}
    if job["status"] not in TERMINAL:
        age = time.time() - datetime.fromisoformat(job["updated_at"]).timestamp()
        if age <= 30 or alive(job.get("pid")):
            return job
        if alive(job.get("child_pid")):
            return {**job, "status": "orphaned", "error": "监督进程已退出，子任务仍在运行，暂不启动新任务"}
        job.update(status="interrupted", error="后台进程意外退出，可重新启动任务", updated_at=utc_now())
        save(path, job)
    if lock.exists() and lock.read_text().strip() == job_id:
        lock.unlink()
    return None


def launch(kind, params, title, root=ROOT, jobs=JOBS):
    jobs.mkdir(parents=True, exist_ok=True)
    if active_job(jobs):
        raise ValueError("已有任务运行中，请等待完成或先停止任务")
    job_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output_name = ("binance_usdm_" if kind == "futures_data" else "web_") + job_id
    command, target = command_for(kind, params, output_name, root)
    lock = jobs / "active.lock"
    try:
        with lock.open("x") as handle:
            handle.write(job_id)
    except FileExistsError:
        raise ValueError("另一个任务已启动，请刷新状态") from None
    folder = jobs / job_id
    try:
        folder.mkdir()
        job = {"id": job_id, "kind": kind, "title": title, "params": params, "output_name": output_name, "output": str(target) if target else None, "status": "starting", "created_at": utc_now(), "updated_at": utc_now(), "pid": None, "command": command}
        save(folder / "job.json", job)
        flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS if os.name == "nt" else 0
        with (folder / "worker.log").open("ab") as handle:
            subprocess.Popen([command[0], "-u", "-B", "-m", "dashboard.jobs", "--run", job_id], cwd=root, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, creationflags=flags, start_new_session=os.name != "nt")
        return job
    except Exception as error:
        if (folder / "job.json").exists():
            job.update(status="failed", error=str(error), updated_at=utc_now())
            save(folder / "job.json", job)
        if lock.exists() and lock.read_text().strip() == job_id:
            lock.unlink()
        raise


def cancel(job_id, jobs=JOBS):
    if not re.fullmatch(r"\d{8}_\d{6}_[a-f0-9]{8}", job_id):
        raise ValueError("任务编号无效")
    job = json.loads((jobs / job_id / "job.json").read_text(encoding="utf-8"))
    if job["status"] not in TERMINAL:
        (jobs / job_id / "cancel").touch()


def history(jobs=JOBS):
    rows = []
    for path in sorted(jobs.glob("*/job.json"), reverse=True):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return rows


def log_tail(job_id, jobs=JOBS):
    path = jobs / job_id / "output.log"
    if not path.exists():
        path = jobs / job_id / "worker.log"
    if not path.exists():
        return "正在准备运行环境…"
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 14000))
        return handle.read().decode("utf-8", errors="replace")


def work(job_id):
    if not re.fullmatch(r"\d{8}_\d{6}_[a-f0-9]{8}", job_id):
        raise ValueError("Invalid job id")
    folder = JOBS / job_id
    path = folder / "job.json"
    job = json.loads(path.read_text(encoding="utf-8"))
    child = None
    try:
        job.update(pid=os.getpid(), status="running", updated_at=utc_now())
        save(path, job)
        command, _ = command_for(job["kind"], job["params"], job["output_name"])
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1")
        with (folder / "output.log").open("ab") as handle:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            job["child_pid"] = child.pid
            while child.poll() is None:
                if (folder / "cancel").exists():
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    job["status"] = "cancelled"
                    break
                job["updated_at"] = utc_now()
                save(path, job)
                time.sleep(1)
            job["exit_code"] = child.returncode
            if job["status"] != "cancelled":
                job["status"] = "completed" if child.returncode == 0 else "failed"
                if child.returncode:
                    job["error"] = "任务退出异常，详情见下方日志；数据更新可续导，训练请重新创建实验。"
    except Exception as error:
        job.update(status="failed", error=str(error))
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        job["updated_at"] = utc_now()
        save(path, job)
        lock = JOBS / "active.lock"
        if lock.exists() and lock.read_text().strip() == job_id:
            lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    work(parser.parse_args().run)
