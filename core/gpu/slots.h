// core/gpu/slots.h: a card's constant memory belongs to the whole process. Each gate or cuts object takes a slot of it for its
// own constants, so that feeders with different profiles do not read each other's.
#pragma once
#include <mutex>

namespace octavian {
template <int N> struct Slots_ {
    std::mutex mu;
    bool used[N] = {};
    int take() {
        std::lock_guard<std::mutex> l(mu);
        for (int i = 0; i < N; i++)
            if (!used[i]) {
                used[i] = true;
                return i;
            }
        return -1;
    }
    void give(int i) {
        std::lock_guard<std::mutex> l(mu);
        if (i >= 0) used[i] = false;
    }
};
}
