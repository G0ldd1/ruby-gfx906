#pragma once
#include <hsa/hsa.h>
#include <atomic>
#include <vector>
namespace fake {
struct Want { std::vector<char> bytes; const char * at; bool untouched; };   // hangs on the packet's reserved2 field
extern std::atomic<uint64_t> bad, ran, on_card; extern std::atomic<bool> eager;
void * map(size_t n, int owner, int prot); uint64_t finished(hsa_queue_t *);
}
