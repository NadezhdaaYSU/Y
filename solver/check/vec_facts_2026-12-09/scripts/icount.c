/* icount: run a command and print the user-space instructions and cycles it (and its children)
 * retired, from the CPU's counters (perf_event_open, no perf tool needed).
 *
 *     icount COMMAND [ARGS...]
 *
 * Prints to stderr: "icount instructions N cycles M exit E". Instructions retired do not
 * depend on what else runs on the machine; cycles do somewhat (caches, memory). The child's
 * own exit status is passed on.
 */
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int open_counter(uint64_t config, pid_t pid) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.size = sizeof a;
    a.type = PERF_TYPE_HARDWARE;
    a.config = config;
    a.disabled = 1;
    a.enable_on_exec = 1;
    a.inherit = 1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, pid, -1, -1, 0);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: icount COMMAND [ARGS...]\n");
        return 2;
    }
    int go[2];
    if (pipe(go) != 0) { perror("pipe"); return 2; }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 2; }
    if (pid == 0) {
        char c;
        close(go[1]);
        if (read(go[0], &c, 1) != 1) _exit(127);   /* wait until the counters are attached */
        execvp(argv[1], argv + 1);
        perror("execvp");
        _exit(127);
    }
    close(go[0]);
    int fi = open_counter(PERF_COUNT_HW_INSTRUCTIONS, pid);
    int fc = open_counter(PERF_COUNT_HW_CPU_CYCLES, pid);
    if (fi < 0 || fc < 0) { perror("perf_event_open"); kill(pid, 9); return 2; }
    if (write(go[1], "x", 1) != 1) { perror("write"); return 2; }
    close(go[1]);
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) { perror("waitpid"); return 2; }
    uint64_t ni = 0, nc = 0;
    if (read(fi, &ni, sizeof ni) != sizeof ni || read(fc, &nc, sizeof nc) != sizeof nc) {
        perror("read counter");
        return 2;
    }
    int code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
    fprintf(stderr, "icount instructions %llu cycles %llu exit %d\n",
            (unsigned long long)ni, (unsigned long long)nc, code);
    return code;
}
