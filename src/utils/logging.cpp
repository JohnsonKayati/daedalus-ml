#include <daedalus/utils/logging.h>
#include <cstdlib>
#include <iostream>

bool daedalus_debug_device_enabled() {
    const char* value = std::getenv("DAEDALUS_DEBUG_DEVICE");
    if (value == nullptr) {
        return false;
    }
    const std::string flag(value);
    return !flag.empty() && flag != "0" && flag != "false" && flag != "False";
}

void daedalus_log_device_fallback(const std::string& op,
                                  const std::string& reason) {
    if (!daedalus_debug_device_enabled()) {
        return;
    }
    std::cerr << "[daedalus device] " << op << ": " << reason << std::endl;
}
