// Miners Haven Miner: C interface to VerusHash 2.2 / 2.3 (verus_hash.* and friends are from the Verus
// developers, MIT licence; see the headers).
#include "verus_hash.h"
#include <new>

struct mhv_ctx {
    CVerusHashV2 h;
    CVerusHashV2::State st;
    explicit mhv_ctx(int v) : h(v) {}
};

extern "C" {

// once per process (selects the AES-NI or the portable Haraka)
void mhv_init() { CVerusHashV2::init(); }

int mhv_optimized() { return IsCPUVerusOptimized() ? 1 : 0; }

// one per thread: the clhash key lives in thread-local storage. `solution_version` is the
// block's solution version: 9 and up is VerusHash 2.3 (Verus v1.3.0, Dec 4 2026), below is 2.2
void *mhv_new(int solution_version)
{
    int v = solution_version >= SOLUTION_VERUSHHASH_V2_3 ? SOLUTION_VERUSHHASH_V2_3 : SOLUTION_VERUSHHASH_V2_2;
    return new (std::nothrow) mhv_ctx(v);
}
void mhv_free(void *c) { delete (mhv_ctx *)c; }

// hash `len` bytes once and keep the state
void mhv_prefix(void *c, const unsigned char *data, size_t len)
{
    mhv_ctx *x = (mhv_ctx *)c;
    x->h.Reset();
    x->h.Write(data, len);
    x->h.SaveState(x->st);
}

// prefix state + tail -> VerusHash result
void mhv_tail(void *c, const unsigned char *tail, size_t len, unsigned char out[32])
{
    mhv_ctx *x = (mhv_ctx *)c;
    x->h.RestoreState(x->st);
    x->h.Write(tail, len);
    x->h.Finalize2b(out);
}

// whole input in one go (reference for tests)
void mhv_full(void *c, const unsigned char *data, size_t len, unsigned char out[32])
{
    mhv_ctx *x = (mhv_ctx *)c;
    x->h.Reset();
    x->h.Write(data, len);
    x->h.Finalize2b(out);
}

}
