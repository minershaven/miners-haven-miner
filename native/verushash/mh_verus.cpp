// Miners Haven Miner: C interface to VerusHash 2.2 (verus_hash.* and friends are from the Verus
// developers, MIT licence; see the headers).
#include "verus_hash.h"
#include <new>

struct mhv_ctx {
    CVerusHashV2 h;
    CVerusHashV2::State st;
    mhv_ctx() : h(SOLUTION_VERUSHHASH_V2_2) {}
};

extern "C" {

// once per process (selects the AES-NI or the portable Haraka)
void mhv_init() { CVerusHashV2::init(); }

int mhv_optimized() { return IsCPUVerusOptimized() ? 1 : 0; }

// one per thread: the clhash key lives in thread-local storage
void *mhv_new() { return new (std::nothrow) mhv_ctx(); }
void mhv_free(void *c) { delete (mhv_ctx *)c; }

// hash `len` bytes once and keep the state
void mhv_prefix(void *c, const unsigned char *data, size_t len)
{
    mhv_ctx *x = (mhv_ctx *)c;
    x->h.Reset();
    x->h.Write(data, len);
    x->h.SaveState(x->st);
}

// prefix state + tail -> VerusHash 2.2 result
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
