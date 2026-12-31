// core/gpu/cardbusy.h: how much of the time the card runs our kernels, and which stage's. A thread marks its kernels with
// card_on(stage) before the first launch of a group and card_off() before the blocking copy or wait that ends it; the card's
// own clock (two events a group) gives the group's interval. The busy time is the union of all threads' intervals; where
// groups of several stages overlap, each gets an equal part. OCTAVIAN_NO_BUSY=1: no events, the shares read 0.
#pragma once
#include <string>

namespace octavian {
enum CardStage { CARD_GATE, CARD_CUTS, CARD_FLOODS, CARD_FINE, CARD_SCREEN, CARD_TABLES, CARD_SCAN, CARD_SHARE, CARD_STAGES };
// (nothing if the thread's group is open already)
void card_on(int stage, void *stream = nullptr);
void card_off();
// the open group ends and one of another stage begins, with no wait between
void card_next(int stage);
// seconds of the time from the first group to `upto`
struct CardBusy {
    double busy = 0, stage[CARD_STAGES] = {}, upto = 0;
};
// up to 5 s ago (a group is known only once its thread has read it); last: up to now, every thread that used the card has ended
CardBusy card_busy(bool last = false);
// "card busy 93.1%: gate 21.0%, cuts 14.2%, ..." since `before`; seconds: of so many (0: of the time between the two)
std::string card_line(const CardBusy &now, const CardBusy &before = {}, double seconds = 0);
}
