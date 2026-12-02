# Pull the cap_round results (all run summaries + per-item logs + profile
# outputs + the 4M OOM logs) from the A800 to local eval_results/cap_round.
import os
import stat as statmod

import paramiko

HOST = os.environ["A800_HOST"]
PORT = int(os.environ["A800_PORT"])
LOCAL_ROOT = os.path.join(r"F:\project\CV", "eval_results", "cap_round")
REMOTE_DIRS = {
    "/root/cv/eval_results/cap_round": LOCAL_ROOT,          # run outputs + profiles
    "/root/logs_cap": os.path.join(r"F:\project\CV", "eval_results", "cap_round", "_logs"),
}
n = 0
cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username="root",
            password=os.environ["A800_PW"], timeout=30,
            look_for_keys=False, allow_agent=False)
sftp = cli.open_sftp()

def walk(rdir, ldir):
    global n
    os.makedirs(ldir, exist_ok=True)
    for entry in sftp.listdir_attr(rdir):
        rp = f"{rdir}/{entry.filename}"
        lp = os.path.join(ldir, entry.filename)
        if statmod.S_ISDIR(entry.st_mode):
            walk(rp, lp)
        else:
            sftp.get(rp, lp)
            n += 1

for rdir, ldir in REMOTE_DIRS.items():
    walk(rdir, ldir)
cli.close()
print(f"PULLED {n} files -> {LOCAL_ROOT}")
