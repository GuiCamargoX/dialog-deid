"""Check release files for common privacy risks without printing matched content."""
import argparse
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "local path": re.compile(
        r"(?i)/(?:home|Users|mnt|Volumes|media|tmp|root)/|[a-z]:[\\/]+Users[\\/]|file:/{3}"
    ),
    "possible session ID": re.compile(r"(?<![a-zA-Z0-9])[A-Z]{2}\d{5}(?!\d)"),
    "credential": re.compile(
        r"(?:AKIA|ASIA)[A-Z0-9]{16}|hf_[A-Za-z0-9]{20,}|gh[pousr]_\w{20,}|"
        r"AIza[\w-]{32,}|sk-[\w-]{20,}|-----BEGIN (?:\w+ )?PRIVATE KEY-----"
    ),
    "possible secret": re.compile(
        r"""(?i)\b\w*(?:api_key|access_key_id|secret_access_key|speech_key|password|token)["']?\s*[:=]\s*"""
        r"""["']?(?!your[_-])[a-z0-9_+/.-]{16,}"""
    ),
    "file sharing link": re.compile(
        r"https?://(?:[\w.-]+\.)?(?:drive\.google\.com|dropbox\.com|sharepoint\.com|"
        r"onedrive\.live\.com|1drv\.ms|mega\.nz)/", re.I
    ),
    "clinical download link": re.compile(r"\[.*?PSYCHS.*?\]\(https?://", re.I),
}
PRIVATE_FILE = re.compile(
    r"^(?:data|results)/|(?:^|/)(?:\.env(?:\..+)?|credentials[^/]*\.json|"
    r"[^/]*(?:service-account[^/]*|-google)\.json|gold\.json|metadata\.csv)$|"
    r"\.(?:wav|flac|mp3|m4a|ogg|mp4|rttm|jsonl|parquet|pem|key|zip)$", re.I
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check(name, staged):
    # Never open restricted artifacts or follow a link outside the checkout.
    if PRIVATE_FILE.search(name) and name != ".env.example":
        yield "restricted file type or location"
        return
    path = ROOT / name
    if staged:
        content = git("show", f":{name}")
    elif not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        yield "missing file or symbolic link"
        return
    else:
        content = path.read_bytes()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        yield "binary or non-UTF-8 file needs review"
        return
    for number, line in enumerate(text.splitlines(), 1):
        for category, pattern in RULES.items():
            if pattern.search(line):
                yield f"line {number}: {category}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true",
                        help="Check the entire Git index instead of working files.")
    args = parser.parse_args()
    options = [] if args.staged else ["--others", "--exclude-standard"]
    names = git("ls-files", "-z", "--cached", *options).decode().split("\0")[:-1]
    if not args.staged:
        deleted = set(git("ls-files", "-z", "--deleted").decode().split("\0"))
        names = [name for name in names if name not in deleted]
    count = 0
    for index, name in enumerate(names, 1):
        if any(rule.search(name) for rule in RULES.values()):
            print(f"file #{index}: potentially sensitive filename")
            count += 1
            continue
        label = f"file #{index}" if PRIVATE_FILE.search(name) else name
        for finding in check(name, args.staged):
            print(f"{label}: {finding}")
            count += 1
    print(f"Checked {len(names)} files; {count} findings.")
    return int(count > 0)


if __name__ == "__main__":
    raise SystemExit(main())
