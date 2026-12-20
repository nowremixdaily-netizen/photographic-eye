"""攝影眼後台自動更新：每 60 秒 git fetch，有新 commit 才 pull + 重啟。
不用 LLM。失敗自動回退到舊版，舊版繼續跑；失敗過的 commit 記下來不重試，
等更新的 commit 出現才再試（避免每分鐘殺後台重啟的死循環）。
重啟方式：殺掉 8000 port 的 uvicorn，run.ps1 看門狗 2 秒內自動拉起新版。
.env、模型權重等 gitignore 檔案不受 pull / reset 影響。
注意：Windows 上 os.kill(pid, 0) 會真的 TerminateProcess，不能拿來檢查存活，
單一實例改用 named mutex。
"""
import subprocess, time, os, sys, urllib.request, py_compile, datetime

REPO = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(REPO, "auto_update.log")
FAILED = os.path.join(REPO, "auto_update.failed")  # 上次失敗的 commit，不重試
HEALTH = "http://127.0.0.1:8000/health"
_state = {"fetch_fail_logged": 0, "skip_logged": None}
# Windows: pythonw 底下呼叫 console 子行程（git/netstat/taskkill）會閃出黑窗，
# 加 CREATE_NO_WINDOW 完全隱藏（2026-12-20 使用者回報每分鐘跳窗修正）
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def git(*args):
    r = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=_NO_WINDOW)
    return r.returncode, r.stdout.strip()


def kill_port_8000():
    # Windows: 從 netstat 找 LISTENING 的 PID，只殺那一個
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                         encoding="utf-8", errors="replace",
                         creationflags=_NO_WINDOW).stdout
    for ln in out.splitlines():
        p = ln.split()
        if len(p) >= 5 and p[1].endswith(":8000") and p[3] == "LISTENING":
            subprocess.run(["taskkill", "/PID", p[4], "/F"], capture_output=True,
                           creationflags=_NO_WINDOW)
            return p[4]
    return None


def wait_health(seconds=90):
    time.sleep(3)  # 先等舊 process 真的死透，避免舊版還在回 200 的假陽性
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            with urllib.request.urlopen(HEALTH, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def mark_failed(remote, why):
    with open(FAILED, "w", encoding="utf-8") as f:
        f.write(remote + "\n")
    log(f"{remote[:7]} {why}，已記下不重試，等更新的 commit")


def update_once():
    rc, _ = git("fetch", "origin", "main")
    if rc != 0:
        if time.time() - _state["fetch_fail_logged"] > 3600:
            _state["fetch_fail_logged"] = time.time()
            log("fetch 失敗（網路或權限），維持舊版，1 小時內不重複記錄")
        return
    _, head = git("rev-parse", "HEAD")
    _, remote = git("rev-parse", "origin/main")
    if head == remote:
        return
    if os.path.exists(FAILED) and open(FAILED, encoding="utf-8").read().strip() == remote:
        return  # 這版失敗過，不重試
    _, dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        if _state["skip_logged"] != remote:
            _state["skip_logged"] = remote
            log(f"skip {remote[:7]}: 本地有未 commit 修改，不覆蓋")
        return
    rc, _ = git("pull", "--ff-only", "origin", "main")
    if rc != 0:
        if _state["skip_logged"] != remote:
            _state["skip_logged"] = remote
            log(f"pull 失敗 {remote[:7]}（可能 untracked 檔案擋住），維持舊版 {head[:7]}")
        return
    # 語法檢查改過的 .py，不過就回退、不重啟
    _, changed = git("diff", "--name-only", head, "HEAD")
    for fn in changed.splitlines():
        if fn.endswith(".py") and os.path.exists(os.path.join(REPO, fn)):
            try:
                py_compile.compile(os.path.join(REPO, fn), doraise=True)
            except Exception:
                git("reset", "--hard", head)
                mark_failed(remote, f"語法錯誤 {fn}，已回退 {head[:7]}，不重啟")
                return
    pid = kill_port_8000()
    if wait_health():
        log(f"更新完成 {head[:7]} -> {remote[:7]}，health OK (killed pid {pid})")
        if "auto_update.py" in changed.splitlines():
            log("auto_update.py 本身有更新，自我重啟載入新版")
            os.environ["AUTO_UPDATE_RESTART"] = "1"
            os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)])
    else:
        git("reset", "--hard", head)
        kill_port_8000()
        ok = wait_health()
        mark_failed(remote, f"health 失敗，已回退 {head[:7]}，舊版 health={'OK' if ok else 'FAIL'}")


def acquire_single_instance():
    """Windows named mutex；自我重啟時等舊實例釋放最多 10 秒。"""
    if sys.platform != "win32":
        return True
    import ctypes
    kernel32 = ctypes.windll.kernel32
    deadline = time.time() + (10 if os.environ.get("AUTO_UPDATE_RESTART") else 0)
    while True:
        handle = kernel32.CreateMutexW(None, False, "photographic-eye-auto-update")
        if kernel32.GetLastError() != 183:  # ERROR_ALREADY_EXISTS
            globals()["_mutex_handle"] = handle  # 持有到 process 結束
            return True
        kernel32.CloseHandle(handle)
        if time.time() >= deadline:
            return False
        time.sleep(0.5)


def main():
    if not acquire_single_instance():
        return  # 已有一個在跑
    log("auto_update 啟動")
    while True:
        try:
            update_once()
        except Exception as e:
            log(f"例外: {e}")
        time.sleep(60)


if __name__ == "__main__":
    main()

