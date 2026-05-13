#pragma once
#include <string>

bool daedalus_debug_device_enabled();
void daedalus_log_device_fallback(const std::string& op,
                                  const std::string& reason);
