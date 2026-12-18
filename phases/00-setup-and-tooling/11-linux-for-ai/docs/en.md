# Linux for AI

> Most AI runs on Linux. Know the operating system well enough to administer any remote GPU box.

**Type:** Learn
**Languages:** --
**Prerequisites:** Phase 0, Lessons [01](../../01-dev-environment/docs/en.md) and [10](../../10-terminal-and-shell/docs/en.md)
**Time:** ~45 minutes

## Learning Objectives

- Navigate the Linux file system hierarchy and perform essential file operations from the command line
- Manage file permissions and ownership with `chmod` and `chown` to resolve "Permission denied" errors
- Install system packages with `apt`, manage background services with `systemd`, and reclaim disk space
- Identify macOS-to-Linux differences and WSL2 specifics when operating on remote machines

## The Problem

Many developers work locally on macOS or Windows. The moment you connect to a cloud GPU instance on Lambda, RunPod, or EC2, your session starts on Ubuntu Linux. There is no graphical desktop. [Lesson 10](../../10-terminal-and-shell/docs/en.md) covered shell pipelines, `tmux`, and SSH file transfers. This lesson covers the Linux operating system itself: directory layout, permissions, system packages, services, disk quotas, and OS differences.

## File System Layout

Linux organizes everything under a single root `/`. There is no `C:\` or `/Volumes`. Key directories on a Linux machine:

```mermaid
graph TD
    root["/"] --> home["home/your-username/<br/>Your files: clone repos, run training"]
    root --> tmp["tmp/<br/>Temporary files, cleared on reboot"]
    root --> usr["usr/<br/>System programs and libraries"]
    root --> etc["etc/<br/>System configuration files"]
    root --> varlog["var/log/<br/>System and service logs"]
    root --> mnt["mnt/ or /media/<br/>Mounted drives and network volumes"]
    root --> proc["proc/ and /sys/<br/>Virtual files: kernel and hardware info"]
```

Your home directory is `~` or `/home/your-username`. Almost everything you build lives here or on a mounted volume under `/mnt` or `/data`.

## Files and Directories

[Lesson 10](../../10-terminal-and-shell/docs/en.md) introduced `pwd`, `ls -la`, `cd`, `grep`, and `tail -f`. Combine them with these core file-manipulation commands:

```bash
mkdir my-project            # Create a directory
mkdir -p data/raw/splits    # Create nested directories in one step
touch notes.txt             # Create an empty file or update timestamp

cp file.txt backup.txt      # Copy a file
cp -r src/ src-backup/      # Copy a directory recursively

mv old.txt new.txt          # Rename a file
mv file.txt /tmp/           # Move a file

rm file.txt                 # Delete a file permanently (no Trash folder)
rm -rf my-dir/              # Delete a directory and everything inside

less training.log           # Scroll through a large file (press q to quit)
find . -name "*.ckpt" -size +1G   # Find checkpoints larger than 1 GB
```

`rm -rf` is permanent and has no undo. Check the path twice before pressing Enter.

## Permissions and Ownership

Every file in Linux has an owner, a group, and three sets of read (`r`), write (`w`), and execute (`x`) permission bits:

```bash
ls -l train.sh
# -rwxr-xr-- 1 ubuntu ubuntu 2048 Mar 19 10:00 train.sh
#  ^^^             owner permissions: read, write, execute (7)
#     ^^^          group permissions: read, execute (5)
#        ^^^       everyone else: read only (4)
```

Common fixes for `Permission denied` errors:

```bash
chmod +x train.sh                   # Add execute permission to a script
chmod 755 deploy.sh                 # Owner: rwx (7), group/others: r-x (5)
chmod 600 ~/.ssh/id_ed25519         # Owner: rw- (6), no access for others (required by SSH)

sudo chown -R ubuntu:ubuntu /data   # Give your user ownership of a mounted volume
```

## Users and sudo

You normally log in as an unprivileged user (such as `ubuntu`). System-wide changes require root (administrator) privileges via `sudo`:

```bash
whoami                      # Print current username
id                          # Print user ID (UID) and group memberships (e.g., docker)
sudo apt update             # Run a single command with root privileges
```

Do not run Python training scripts or `uv pip install` under `sudo`. Running user workloads as root creates root-owned files in your project and pollutes system Python.

## Package Management (apt)

Ubuntu and Debian manage system libraries and command-line tools with `apt`:

```bash
sudo apt update                         # Refresh package index (always run first)
sudo apt install -y htop nvtop tmux     # Install packages (-y skips confirmation)
apt list --installed                    # List installed packages
sudo apt remove htop                    # Remove a package
```

Bootstrap a fresh Ubuntu GPU instance with the common build and monitoring tools:

```bash
sudo apt update && sudo apt install -y \
    build-essential git curl wget tmux htop unzip python3-venv
```

## Services and Signals (systemd)

[Lesson 10](../../10-terminal-and-shell/docs/en.md) covered interactive job control and `htop`. Long-lived background daemons (such as Docker, SSH, nginx, or an inference server) are managed by `systemd`:

```bash
sudo systemctl status docker        # Check whether a service is active
sudo systemctl restart docker       # Restart after a config change
sudo systemctl enable nginx         # Start service automatically on boot
journalctl -u docker -n 50          # Read the last 50 log lines for a service
```

When stopping a hung process by PID, send a polite termination signal before forcing exit:

```bash
kill 12345                  # Sends SIGTERM: lets Python flush files and clean up
kill -9 12345               # Sends SIGKILL: immediate kernel termination (last resort)
```

## Disk Space and Cache Cleanup

Cloud GPU root disks are often small (30-100 GB), and model caches fill them quickly:

```bash
df -h                                               # Free space across all mounted drives
du -sh ~/.cache/* | sort -h                         # Largest folders inside ~/.cache
du -h --max-depth=1 / 2>/dev/null | sort -hr | head -20  # Top space consumers on /
```

Reclaim disk space without deleting active source code:

```bash
uv cache clean              # Clear uv wheel cache (or: pip cache purge)
sudo apt clean              # Clear downloaded .deb archives
rm -rf ~/.cache/huggingface/hub/models--old-model   # Remove unused cached weights
```

## WSL2 for Windows Users

On Windows, WSL2 runs a real Linux kernel inside a lightweight utility VM:

```bash
# In Administrator PowerShell
wsl --install -d Ubuntu-24.04
```

Keep datasets and repositories inside the Linux filesystem (`~/projects`), not under `/mnt/c/Users/...`, because cross-OS filesystem reads under `/mnt/c` are significantly slower during data loading. Install the NVIDIA GPU driver on Windows only (never install a Linux NVIDIA display driver inside WSL2), and CUDA works automatically inside Ubuntu.

## macOS to Linux Differences

Common differences when moving scripts from a Mac laptop to a Linux GPU server:

| macOS | Linux | Notes |
|-------|-------|-------|
| `brew install` | `sudo apt install` | Library packages often add `-dev`, such as `libreadline-dev` |
| `open file.txt` | `xdg-open file.txt` | Headless servers have no GUI: inspect files with `cat` or `less` |
| `pbcopy` / `pbpaste` | Unavailable | Local clipboard pipes do not exist over remote SSH sessions |
| `~/.zshrc` | `~/.bashrc` | macOS defaults to `zsh`, while Ubuntu servers default to `bash` |
| `/opt/homebrew/` | `/usr/bin/`, `/usr/local/bin/` | Executables and headers live in standard FHS directories |
| `sed -i '' 's/a/b/' file` | `sed -i 's/a/b/' file` | BSD `sed` on macOS requires `''` after `-i`, GNU `sed` on Linux forbids it |
| Case-insensitive APFS | Case-sensitive ext4/xfs | `Model.py` and `model.py` are two distinct files on Linux |
| `\n` line endings | `\n` line endings | Windows `\r\n` breaks Linux shell scripts (fix with `sed -i 's/\r$//' script.sh`) |

```figure
s0-process-fork
```

## Exercises

1. Connect to a Linux machine (or WSL2), create a folder in `~`, create three empty files with `touch`, and verify ownership and permissions with `ls -la`.
2. Write a one-line shell script `hello.sh` containing `#!/usr/bin/env bash` and `echo "ready"`. Run `./hello.sh` to trigger `Permission denied`, fix it with `chmod +x`, and run it again.
3. Install `htop` with `apt`, sort processes by memory usage, and identify the top memory consumer.
4. Check available disk space with `df -h`, then list the largest subdirectories in `~/.cache` sorted by size.
5. Inspect a system service with `systemctl status` (such as `ssh` or `docker`) and read its recent logs with `journalctl -n 20`.

### Hints

**Exercise 1.** Run `cd ~`, `mkdir linux-check`, `cd linux-check`, and `touch a.txt b.txt c.txt`. In `ls -la`, confirm that all three files have size `0` and show your username as owner.

**Exercise 2.** Before `chmod +x hello.sh`, `ls -l hello.sh` shows `-rw-r--r--` with no `x` bit, so `./hello.sh` fails. After `chmod +x hello.sh`, `ls -l` shows `-rwxr-xr-x` and `./hello.sh` prints `ready`.

**Exercise 3.** Run `sudo apt update && sudo apt install -y htop`, launch `htop`, and press `F6` to sort by `MEM%`. The top row shows the process using the most RAM.

**Exercise 4.** Run `df -h` and check the `Avail` column for `/` or `/home`. Then run `du -sh ~/.cache/* | sort -h` so the largest cache directory appears last.

**Exercise 5.** Run `systemctl status ssh` (or `systemctl status docker`) and check the `Active:` line. Follow with `sudo journalctl -u ssh -n 20` to inspect recent service events.
