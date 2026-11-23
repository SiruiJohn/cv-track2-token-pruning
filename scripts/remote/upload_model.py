# Resumable model upload local -> A800. Sequential, chunked, retry-on-drop;
# resumes from remote file size on each reconnect. SFTP long connections on
# this box get killed every ~15-20 min, so chunk+resume is mandatory.
import os
import time

import paramiko

HOST, PORT, USER = os.environ["A800_HOST"], int(os.environ["A800_PORT"]), "root"
LOCAL_DIR = r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct"
REMOTE_DIR = "/root/cv/data/models/Qwen2.5-VL-3B-Instruct"
CHUNK = 8 * 2**20  # 8 MiB
FILES = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER,
                password=os.environ["A800_PW"], timeout=30,
                look_for_keys=False, allow_agent=False)
    sftp = cli.open_sftp()
    sftp.chdir(REMOTE_DIR)
    return cli, sftp


def upload_resumable(name):
    local = os.path.join(LOCAL_DIR, name)
    total = os.path.getsize(local)
    tmp = name + ".upload"
    attempt = 0
    done = 0
    while True:
        attempt += 1
        cli = None
        try:
            cli, sftp = connect()
            try:
                done = sftp.stat(tmp).st_size
            except FileNotFoundError:
                done = 0
            if done >= total:
                print(f"{name}: complete ({total/2**30:.2f} GiB)", flush=True)
                return True
            src = open(local, "rb")
            src.seek(done)
            dst = sftp.open(tmp, "ab")
            dst.set_pipelined(True)
            t0, start = time.time(), done
            while True:
                buf = src.read(CHUNK)
                if not buf:
                    break
                dst.write(buf)
                done += len(buf)
            dst.flush()
            dst.close()
            src.close()
            print(f"{name}: attempt {attempt} wrote "
                  f"{(done-start)/2**20/dt if (dt:=time.time()-t0) > 0 else 0:.1f} MB/s, "
                  f"now at {done/2**30:.2f}/{total/2**30:.2f} GiB", flush=True)
            if done >= total:
                print(f"{name}: complete", flush=True)
                return True
        except Exception as e:
            print(f"{name}: attempt {attempt} failed: {type(e).__name__} "
                  f"{str(e)[:80]}, retrying from {done/2**30:.2f} GiB", flush=True)
            time.sleep(5)
        finally:
            try:
                if cli:
                    cli.close()
            except Exception:
                pass


ok = True
for f in FILES:
    ok = upload_resumable(f) and ok
print("ALL_SHARDS_DONE" if ok else "UPLOAD_FAILED")
