// Registers hotrod. Its source is all in this folder; build.py join makes one object of it in which only these two names are visible, so its older copy of Ruby does not meet this one
#include "../../src/engine/engine.h"
g9plug::Offer q4fast_check(const g9plug::Want & w);
std::unique_ptr<g9plug::Engine> q4fast_load(const g9plug::Want & w, const g9plug::Offer & o);
static g9plug::Register r({"hotrod", g9plug::API, 0, q4fast_check, q4fast_load, g9plug::CAN_IMAGES | g9plug::CAN_SPLIT | g9plug::CAN_HOST_KV});
