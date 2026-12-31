// core/stop.hpp: Ctrl-C and SIGTERM for the engines. The two signals are blocked in every thread, so none lands inside a
// GPU driver call (a CUDA call interrupted by one can spin forever and the engine never exits), and one thread takes
// them and raises the flag. Call it before any other thread (or the GPU runtime) starts: threads inherit the mask.
#pragma once
#include <csignal>
#include <pthread.h>
#include <thread>

namespace octavian {
inline void catch_stop(volatile sig_atomic_t &flag) {
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set, nullptr);
    std::thread([set, &flag] {
        int sig;
        while (sigwait(&set, &sig) == 0) flag = 1;
    }).detach();
}
}
