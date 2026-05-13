#include <pybind11/pybind11.h>
#include <daedalus/device/device.h>

#include <string>

namespace py = pybind11;

void bind_device(py::module_& m) {
    py::enum_<DeviceType>(m, "DeviceType")
        .value("CPU",  DeviceType::CPU)
        .value("CUDA", DeviceType::CUDA)
        .export_values();

    py::class_<Device>(m, "Device")
        .def(py::init<>())
        .def(py::init<DeviceType, int>(), py::arg("type"), py::arg("index"))
        .def("is_cpu",  &Device::is_cpu)
        .def("is_cuda", &Device::is_cuda)
        .def_readwrite("type",  &Device::type)
        .def_readwrite("index", &Device::index)
        .def("__eq__",   &Device::operator==)
        .def("__ne__",   &Device::operator!=)
        .def("__repr__", [](const Device& d) -> std::string {
            if (d.is_cpu()) return "device('cpu')";
            return "device('cuda:" + std::to_string(d.index) + "')";
        });
}
