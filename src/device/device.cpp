#include <daedalus/device/device.h>
#include <stdexcept>

Device::Device() : type(DeviceType::CPU), index(0) {}
Device::Device(DeviceType dt, int i) : type(dt), index(i) {}

bool Device::is_cpu() const{
    return type == DeviceType::CPU;
}

bool Device::is_cuda() const{
    return type == DeviceType::CUDA;
}

bool Device::operator==(const Device& other) const{
    return type == other.type && index == other.index;
}

bool Device::operator!=(const Device& other) const{
    return !(*this == other);
}

Device device_from_string(const std::string& s) {
    if (s == "cpu")
        return Device(DeviceType::CPU, 0);
    if (s == "cuda")
        return Device(DeviceType::CUDA, 0);
    if (s.rfind("cuda:", 0) == 0) {
        int idx = std::stoi(s.substr(5));
        return Device(DeviceType::CUDA, idx);
    }
    throw std::invalid_argument(
        "unknown device '" + s + "'; expected 'cpu' or 'cuda[:N]'");
}

std::string device_to_string(const Device& d) {
    if (d.is_cpu()) return "cpu";
    return "cuda:" + std::to_string(d.index);
}