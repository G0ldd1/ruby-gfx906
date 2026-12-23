#pragma once

#include <cstdlib>

namespace g9 {

inline int ink_group_mask() {
    const char * value = std::getenv("G9_INK_GROUP_MASK");
    if (!value || value[0] < '1' || value[0] > '3' || value[1] != '\0') return 0;
    return value[0] - '0';
}

inline int ink_group_override() {
    const char * value = std::getenv("G9_INK_GROUP");
    if (!value || (value[0] != '2' && value[0] != '4') || value[1] != '\0') return 0;
    return value[0] - '0';
}

} // namespace g9
