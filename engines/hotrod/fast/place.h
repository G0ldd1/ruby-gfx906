// The layout of a routed expert matrix as it was before the loader spread its experts (place.cpp): what the layout checks compare with.
#pragma once
#include "repack.h"
namespace g9 {
inline V4Layout tight(V4Layout L){L.mat_bytes=(size_t)L.n_rg*L.rg_bytes;L.bytes=L.mat_bytes*L.n_mat;return L;}
size_t expert_extra();
size_t expert_slot(const uint8_t*w);   // bytes from one expert to the next in the matrix at w, 0 when they lie one after the other
}
