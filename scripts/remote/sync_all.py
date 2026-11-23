# Full training-asset sync remote -> local (models, features, necessity,
# eval_results, run logs). Skips files already present with the same size.
import os
import stat as statmod

import paramiko

HOST, PORT, USER = os.environ["A800_HOST"], int(os.environ["A800_PORT"]), "root"
JOBS = [
    ("/root/cv/models", r"F:\project\CV\models"),
    ("/root/cv/features", r"F:\project\CV\features"),
    ("/root/cv/necessity", r"F:\project\CV\necessity"),
    ("/root/cv/eval_results", r"F:\project\CV\eval_results\a800"),
]
LOGS = ["/root/mine4.log", "/root/mine3.log", "/root/p2_eval.log", "/root/p2_gen.log",
        "/root/feat2.log", "/root/resume_chain.log", "/root/a800_chain.log",
        "/root/bench_chain.log", "/root/dl_bench2.log", "/root/warm.log"]


def pull_dir(sftp, rdir, ldir):
    n, skipped = 0, 0
    os.makedirs(ldir, exist_ok=True)
    for entry in sftp.listdir_attr(rdir):
        rp, lp = f"{rdir}/{entry.filename}", os.path.join(ldir, entry.filename)
        if statmod.S_ISDIR(entry.st_mode):
            a, b = pull_dir(sftp, rp, lp)
            n, skipped = n + a, skipped + b
        else:
            if os.path.exists(lp) and os.path.getsize(lp) == entry.st_size:
                skipped += 1
                continue
            sftp.get(rp, lp)
            n += 1
    return n, skipped


def main():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER,
                password=os.environ["A800_PW"], timeout=30,
                look_for_keys=False, allow_agent=False)
    sftp = cli.open_sftp()
    for rd, ld in JOBS:
        n, sk = pull_dir(sftp, rd, ld)
        print(f"{rd}: {n} pulled, {sk} already-current", flush=True)
    os.makedirs(r"F:\project\CV\data\logs\remote", exist_ok=True)
    for lg in LOGS:
        try:
            sftp.get(lg, rf"F:\project\CV\data\logs\remote\{os.path.basename(lg)}")
        except IOError:
            pass
    print("logs synced")
    sftp.close(); cli.close()


if __name__ == "__main__":
    main()
