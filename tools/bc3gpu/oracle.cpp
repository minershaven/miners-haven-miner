#include <bc3/bc3.hpp>
#include <cstring>
extern "C" {
void o_mix512(const unsigned char* in64, unsigned char* out32){ auto d=bc3::bc3mix512(in64); memcpy(out32,d.data(),32); }
void o_hash(const unsigned char* in, unsigned long n, unsigned char* out32){ auto d=bc3::bc3hash(in,n); memcpy(out32,d.data(),32); }
}
