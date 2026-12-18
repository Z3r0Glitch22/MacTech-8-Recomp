/* V14A158 engine hub entry overrides. The generated engine object is rebuilt
 * with the five hub definitions renamed to mt8_orig_F_*; every caller in the
 * engine resolves to these wrappers, which bracket the original hub body with
 * thread-local native capture-context entry/exit. See MT8NativeEngine.c. */
#include "rt.h"

extern void mt8_engine_hub_enter(uint64_t hubId);
extern void mt8_engine_hub_leave(uint64_t hubId);

extern void mt8_orig_F_140b68ad0(CPU *c);
extern void mt8_orig_F_140b69390(CPU *c);
extern void mt8_orig_F_140b69c80(CPU *c);
extern void mt8_orig_F_140b6a500(CPU *c);
extern void mt8_orig_F_140b6df30(CPU *c);

void F_140b68ad0(CPU *c) {
    mt8_engine_hub_enter(0x140b68ad0ull);
    mt8_orig_F_140b68ad0(c);
    mt8_engine_hub_leave(0x140b68ad0ull);
}

void F_140b69390(CPU *c) {
    mt8_engine_hub_enter(0x140b69390ull);
    mt8_orig_F_140b69390(c);
    mt8_engine_hub_leave(0x140b69390ull);
}

void F_140b69c80(CPU *c) {
    mt8_engine_hub_enter(0x140b69c80ull);
    mt8_orig_F_140b69c80(c);
    mt8_engine_hub_leave(0x140b69c80ull);
}

void F_140b6a500(CPU *c) {
    mt8_engine_hub_enter(0x140b6a500ull);
    mt8_orig_F_140b6a500(c);
    mt8_engine_hub_leave(0x140b6a500ull);
}

void F_140b6df30(CPU *c) {
    mt8_engine_hub_enter(0x140b6df30ull);
    mt8_orig_F_140b6df30(c);
    mt8_engine_hub_leave(0x140b6df30ull);
}
