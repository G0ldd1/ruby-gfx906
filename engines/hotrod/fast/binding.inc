#include "session.hpp"
extern "C" q4tx::Binding *q4tx::mi50_tx_binding_v1() noexcept {
    static thread_local q4tx::Binding binding{};
    return &binding;
}
