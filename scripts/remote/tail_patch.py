# Tail-patch uploaded shards: the resumable uploader finishes without an
# explicit flush/close, so the SFTP buffered writer can drop the last few KB.
# Append-only sequential writes imply remote[0:size] == local[0:size], so
# appending the missing tail bytes makes files byte-identical. Verifies sizes.
import os

import paramiko

HOST, PORT, USER = os.environ["A800_HOST"], int(os.environ["A800_PORT"]), "root"
LOCAL = r"F:\project\CV\data\models\Qwen2.5-VL-3B-Instruct"
REMOTE = "/root/cv/data/models/Qwen2.5-VL-3B-Instruct"
FILES = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]

cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username=USER,
            password=os.environ["A800_PW"], timeout=30,
            look_for_keys=False, allow_agent=False)
sftp = cli.open_sftp()
sftp.chdir(REMOTE)

for name in FILES:
    tmp = name + ".upload"
    local_size = os.path.getsize(os.path.join(LOCAL, name))
    try:
        remote_size = sftp.stat(tmp).st_size
    except FileNotFoundError:
        print(f"{name}: no .upload present (already renamed?)")
        continue
    delta = local_size - remote_size
    if delta == 0:
        print(f"{name}: already exact")
    elif 0 < delta <= 4 * 2**20:
        with open(os.path.join(LOCAL, name), "rb") as f:
            f.seek(remote_size)
            tail = f.read(delta)
        with sftp.open(tmp, "ab") as dst:
            dst.write(tail)
            dst.flush()
        now = sftp.stat(tmp).st_size
        assert now == local_size, f"{name}: {now} != {local_size} after patch"
        print(f"{name}: patched +{delta}B -> exact")
    else:
        print(f"{name}: BAD delta {delta} (needs re-upload, not patchable)")
        continue
    sftp.rename(tmp, name)
    assert sftp.stat(name).st_size == local_size
    print(f"{name}: renamed, size verified = {local_size}")
sftp.close()
cli.close()
print("PATCH_DONE")
