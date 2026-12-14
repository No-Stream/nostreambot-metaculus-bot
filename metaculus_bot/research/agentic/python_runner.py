"""Linux child entry point. Apply kernel permissions before reading the research program."""

import errno
import json
import mimetypes
import os
import resource
import sys
import sysconfig
import traceback
from pathlib import Path

import pyseccomp as seccomp
from landlock import FSAccess, Ruleset, landlock_abi_version


def isolate(memory: int, file_size: int) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_size, file_size))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    if landlock_abi_version() < 3:
        raise RuntimeError("Python requires Landlock ABI 3 or later for read-only inputs")
    read = FSAccess.READ_FILE | FSAccess.READ_DIR
    rules = Ruleset()
    rules.allow(
        ".",
        rules=read
        | FSAccess.WRITE_FILE
        | FSAccess.TRUNCATE
        | FSAccess.MAKE_REG
        | FSAccess.MAKE_DIR
        | FSAccess.REMOVE_FILE
        | FSAccess.REMOVE_DIR
        | FSAccess.REFER,
    )
    rules.allow(
        "../inputs",
        "../outputs",
        sysconfig.get_path("stdlib"),
        sysconfig.get_path("purelib"),
        "/usr/lib",
        "/usr/share/zoneinfo",
        rules=read,
    )
    rules.allow("/dev/null", rules=FSAccess.READ_FILE | FSAccess.WRITE_FILE)
    rules.allow(*Path(sys.base_prefix, "lib").glob("*.so*"), rules=FSAccess.READ_FILE)
    rules.apply()
    mimetypes.knownfiles = []
    policy = seccomp.SyscallFilter(defaction=seccomp.ERRNO(errno.EPERM))
    allowed = """
        read write close fstat newfstatat lseek mmap mprotect munmap brk rt_sigaction rt_sigprocmask
        rt_sigreturn pread64 pwrite64 readv writev access pipe pipe2 select pselect6 sched_yield mremap msync
        mincore madvise dup dup2 dup3 nanosleep getitimer alarm setitimer getpid gettid exit exit_group uname
        fcntl flock fsync fdatasync truncate ftruncate getdents getdents64 getcwd chdir fchdir rename renameat
        renameat2 mkdir mkdirat rmdir unlink unlinkat readlink readlinkat gettimeofday getrlimit getrusage
        sysinfo times getuid getgid geteuid getegid getppid getpgrp getgroups sigaltstack statfs fstatfs
        arch_prctl getpriority sched_getaffinity futex set_tid_address clock_gettime clock_getres
        clock_nanosleep openat open stat lstat poll ppoll ioctl set_robust_list prlimit64 getrandom statx rseq
        getcpu restart_syscall sendfile copy_file_range epoll_create1 epoll_ctl epoll_wait eventfd2 faccessat
        faccessat2 fadvise64
    """
    for name in allowed.split():
        policy.add_rule(seccomp.ALLOW, name)
    # Let numerical libraries create threads in this process, never independent children.
    clone_thread = 0x10000
    policy.add_rule(seccomp.ALLOW, "clone", seccomp.Arg(0, seccomp.MASKED_EQ, clone_thread, clone_thread))
    policy.add_rule(seccomp.ERRNO(errno.ENOSYS), "clone3")
    policy.load()


if __name__ == "__main__":
    isolate(int(sys.argv[1]), int(sys.argv[2]))
    sys.path.insert(0, str(Path.cwd()))
    namespace = {"__name__": "__main__"}
    protocol = sys.stdin
    sys.stdin = open("/dev/null")  # noqa: SIM115 reason: stdin stays open for the sandbox lifetime
    for line in protocol:
        request = json.loads(line)
        os.environ["POLARS_OOC_SPILL_DIR"] = request["spill"]
        resource.setrlimit(resource.RLIMIT_FSIZE, (request["space"], int(sys.argv[2])))
        failed = False
        try:
            exec(compile(request["code"], "<research>", "exec"), namespace)  # noqa: S102 reason: execute research only after kernel isolation
        except BaseException:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: report cell failures without losing the session
            traceback.print_exc()
            failed = True
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout.write(request["marker"] + ("1" if failed else "0") + "\n")
        sys.stdout.flush()
