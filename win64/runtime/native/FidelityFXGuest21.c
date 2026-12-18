#include "rt.h"
extern unsigned mt8_ffx_create(void*,void*,void*),mt8_ffx_destroy(void*,void*),mt8_ffx_query(void*,void*),mt8_ffx_configure(void*,void*),mt8_ffx_dispatch(void*,void*);
#define P(x) ((void*)(uintptr_t)(x))
#define F(n) void I_amd_fidelityfx_loader_vk_dll_ffx##n(CPU*c)
F(CreateContext){c->rax=mt8_ffx_create(P(c->rcx),P(c->rdx),P(c->r8));}
F(DestroyContext){c->rax=mt8_ffx_destroy(P(c->rcx),P(c->rdx));}
F(Query){c->rax=mt8_ffx_query(P(c->rcx),P(c->rdx));}
F(Configure){c->rax=mt8_ffx_configure(P(c->rcx),P(c->rdx));}
F(Dispatch){c->rax=mt8_ffx_dispatch(P(c->rcx),P(c->rdx));}
