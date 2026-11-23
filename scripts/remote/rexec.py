# Non-interactive remote command runner for the rented GPU box.
# Usage: python rexec.py "command"            (stream output)
#        python rexec.py --put local remote   (SFTP upload)
# Connection details come from env A800_HOST / A800_PORT (password: A800_PW,
# never hardcode any of the three).
import os
import sys

import paramiko

HOST, PORT, USER = os.environ["A800_HOST"], int(os.environ["A800_PORT"]), "root"


def connect():
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER,
                password=os.environ["A800_PW"], timeout=30,
                look_for_keys=False, allow_agent=False)
    return cli


def main():
    if sys.argv[1] == "--put":
        cli = connect()
        sftp = cli.open_sftp()
        sftp.chdir("/root")  # server SFTP rejects absolute paths; use relative
        import posixpath
        remote = sys.argv[3]
        if remote.startswith("/root/"):
            remote = remote[len("/root/"):]  # sftp cwd is /root
        # create intermediate dirs if needed
        parts = remote.split("/")
        for d in parts[:-1]:
            try:
                sftp.stat(d)
            except FileNotFoundError:
                sftp.mkdir(d)
            sftp.chdir(d)
        sftp.put(sys.argv[2], parts[-1])
        print(f"uploaded {sys.argv[2]} -> {remote}")
        sftp.close()
        cli.close()
        return
    if sys.argv[1] == "--get":
        cli = connect()
        sftp = cli.open_sftp()
        sftp.chdir("/root")
        remote = sys.argv[2]
        if remote.startswith("/root/"):
            remote = remote[len("/root/"):]
        sftp.get(remote, sys.argv[3])
        print(f"downloaded {remote} -> {sys.argv[3]}")
        sftp.close()
        cli.close()
        return
    cmd = sys.argv[1]
    cli = connect()
    _, out, err = cli.exec_command(cmd, timeout=None, get_pty=True)
    for line in iter(out.readline, ""):
        sys.stdout.write(line if line.endswith("\n") else line + "\n")
        sys.stdout.flush()
    cli.close()


if __name__ == "__main__":
    main()
