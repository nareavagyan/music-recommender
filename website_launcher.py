"""Start/reuse the saved recommender independently of notebook kernel state."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

PYTHON = '/usr/local/bin/python3'
PORT = 8501
URL = f'http://127.0.0.1:{PORT}'


def read_state(path):
    try:
        state = json.loads(path.read_text())
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def is_our_process(pid, project):
    try:
        pid = int(pid)
        if pid <= 1:
            return False
        result = subprocess.run(
            ['/bin/ps', '-p', str(pid), '-o', 'command='],
            capture_output=True, text=True, check=False)
        return (result.returncode == 0
                and '-m streamlit run ' in result.stdout
                and str(project / 'improve_app.py') in result.stdout
                and str(project / 'hybrid_improvement_v1') in result.stdout)
    except (ValueError, TypeError):
        return False


def listener_pid():
    result = subprocess.run(
        ['/usr/sbin/lsof', '-nP', f'-iTCP:{PORT}', '-sTCP:LISTEN', '-t'],
        capture_output=True, text=True, check=False)
    return next((int(p) for p in result.stdout.split() if p.isdigit()), None)


def healthy():
    try:
        with urlopen(URL + '/_stcore/health', timeout=2) as response:
            return response.status == 200 and response.read().strip() == b'ok'
    except (OSError, URLError):
        return False


def save_state(path, pid):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps({'pid': pid, 'url': URL}, indent=2) + '\n')
    temporary.replace(path)


def wait_ready(pid, project, timeout=45):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_our_process(pid, project):
            raise RuntimeError('Website stopped during startup. Check hybrid_improvement_v1/website.log.')
        if healthy() and listener_pid() == pid:
            return
        time.sleep(0.25)
    raise RuntimeError('Website did not become ready. Check hybrid_improvement_v1/website.log.')


def ensure_running(project=None):
    project = Path(project or Path(__file__).parent).resolve()
    run = project / 'hybrid_improvement_v1'
    for path in [project / 'improve_app.py', run / 'selection.json',
                 run / 'serving.pt', project / 'restart_data/manifest.json',
                 project / 'restart_data/metadata.sqlite', Path(PYTHON)]:
        if not path.is_file():
            raise FileNotFoundError(f'Required website file is missing: {path}')
    state_path = run / 'website_process.json'
    # Notebook and automatic startup can arrive together; only one may launch.
    with (run / 'website_startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read_state(state_path)
        owner = listener_pid()
        if owner:
            if not is_our_process(owner, project):
                raise RuntimeError(f'Port {PORT} is used by another application. No process was stopped.')
            wait_ready(owner, project)
            save_state(state_path, owner)
            return URL
        # A real bind also catches occupied ports that lsof could not identify.
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', PORT))
            except OSError as error:
                raise RuntimeError(f'Port {PORT} is unavailable. No process was stopped.') from error
        command = [PYTHON, '-m', 'streamlit', 'run', str(project / 'improve_app.py'),
                   '--server.address', '127.0.0.1', '--server.port', str(PORT),
                   '--server.headless', 'true', '--browser.gatherUsageStats', 'false',
                   '--', '--data', str(project / 'restart_data'), '--run', str(run)]
        with (run / 'website.log').open('a') as log:
            process = subprocess.Popen(command, cwd=project, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True)
        save_state(state_path, process.pid)
        wait_ready(process.pid, project)
        # Retire only the positively identified old random-port copy of this app.
        old_pid = previous.get('pid')
        if old_pid != process.pid and is_our_process(old_pid, project):
            try:
                os.kill(int(old_pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        return URL


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path)
    args = parser.parse_args()
    try:
        print('Music website ready: ' + ensure_running(args.project), flush=True)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
